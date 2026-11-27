from Swabian import TimeTagger
import numpy as np
import numba
from numba import types
from numba.typed import List

EDGE_TIMES_ELEM_T = types.ListType(numba.uint64)  # element type of outer list: List[uint64]

class SyncFrequencyCounter(TimeTagger.CustomMeasurement):

    @numba.experimental.jitclass
    class Kernel:

        sync_channel: numba.int32                   # channel index used as sync trigger
        channels: numba.int32[::1]                  # array of measurement channel indices
        n_channels: numba.int64                     # number of signals
        fitting_window: numba.uint64                # fitting window in ps
        _estimator_type: numba.uint8                # type of the counter (Omega, Pi, Lambda)

        _sum_delta_time: numba.int64[::1]           # sum of relative tag times for regression
        _sum_i_delta_time: numba.int64[::1]         # sum of tag times * index for regression
        counts_per_channel: numba.int64[::1]        # number of tags in current window per channel

        _cumulative_counts: numba.int64[::1]        # cumulative cycle counts per channel
        _current_counts: numba.int64[::1]           # cycle counts from current window (for avg freq)
        _last_counts: numba.int64[::1]              # cycle counts from previous window (for avg freq)
        _last_fractional_phase: numba.float64[::1]  # fractional phase from previous window (for avg freq)
        _is_initialized: numba.boolean[::1]         # flags: has each channel seen a valid window yet?

        _current_sync: numba.uint64                 # timestamp of current sync event
        _last_sync: numba.uint64                    # timestamp of last sync event

        _win_first_edge_time_ps: numba.uint64[::1]  # first event within the fitting window
        _win_last_edge_time_ps: numba.uint64[::1]   # last event within the fitting window

        _edge_times: types.ListType(types.ListType(numba.uint64))     # per-channel list-of-lists to store in-window edge times for Lambda

        _out_sync_times: types.ListType(numba.uint64)                 # output: list of sync trigger times
        _out_counts: types.ListType(numba.uint64)                     # output: integer cycle counts
        _out_fractional_phase: types.ListType(numba.float64)          # output: fractional part of phase
        _out_phase: types.ListType(numba.float64)                     # output: total phase
        _out_frequency: types.ListType(numba.float64)                 # output: average frequency
        _out_instantaneous_frequency: types.ListType(numba.float64)   # output: instantaneous frequency
        _out_is_overflow: types.ListType(numba.uint8)                 # output: overflow mask

        _bad_window: numba.boolean    # flag to control the fitting windows is smaller than the sampling interval
        _is_overflow: numba.boolean   # overflow since the current sync, kept across data blocks


        def __init__(self, channels, sync_channel, fitting_window, estimator_type):

            self.channels = channels
            self.n_channels = channels.shape[0]
            self.sync_channel = sync_channel
            self.fitting_window = fitting_window
            self._estimator_type = estimator_type

            # allocate per-channel accumulators
            n = self.n_channels
            self._sum_delta_time = np.zeros(n, dtype=np.int64)
            self._sum_i_delta_time = np.zeros(n, dtype=np.int64)
            self.counts_per_channel = np.zeros(n, dtype=np.int64)

            # state variables for each channel
            self._cumulative_counts = np.zeros(n, dtype=np.int64)
            self._current_counts = np.zeros(n, dtype=np.int64)
            self._last_counts = np.zeros(n, dtype=np.int64)
            self._last_fractional_phase = np.zeros(n, dtype=np.float64)
            self._is_initialized = np.zeros(n, dtype=np.bool_)
            self._current_sync = np.uint64(0)
            self._last_sync = np.uint64(0)

            # events needed to estimate the frequency for avoiding integer overflow
            self._win_first_edge_time_ps = np.zeros(n, dtype=np.uint64)
            self._win_last_edge_time_ps  = np.zeros(n, dtype=np.uint64)

            # allocate per-channel list-of-lists to store in-window edge times (for Lambda)
            self._edge_times = List.empty_list(EDGE_TIMES_ELEM_T)
            for _ in range(n):
                self._edge_times.append(List.empty_list(numba.uint64))

           # prepare output buffers as typed lists
            self._out_sync_times = List.empty_list(numba.uint64)
            self._out_counts = List.empty_list(numba.uint64)
            self._out_fractional_phase = List.empty_list(numba.float64)
            self._out_phase = List.empty_list(numba.float64)
            self._out_frequency = List.empty_list(numba.float64)
            self._out_instantaneous_frequency = List.empty_list(numba.float64)
            self._out_is_overflow = List.empty_list(numba.uint8)

            self._bad_window = False
            self._is_overflow = False

        def push(self, tags):

            n_channels = self.n_channels
            # overflow state of the current window, carried over from the previous data block
            is_overflow = self._is_overflow

            # Iterate over each incoming tag
            for tag in tags:
                # Handle tags different from TimeTag tags
                if tag['type'] != TimeTagger.TagType.TimeTag:
                    if tag['type'] == TimeTagger.TagType.Error:
                        raise TypeError("Error event detected.")
                    elif tag['type'] == TimeTagger.TagType.OverflowBegin:
                        is_overflow = True
                    elif tag['type'] == TimeTagger.TagType.MissedEvents and self._current_sync != 0:
                        # like the edges themselves, lost edges count only after the first sync
                        missed_counts = tag["missed_events"]
                        ch = tag["channel"]
                        for j in range(n_channels):
                            if self.channels[j] == ch:
                                self._cumulative_counts[j] += missed_counts
                    continue

                # If this tag is on the sync channel, flush the current window
                if tag['channel'] == self.sync_channel:
                    self._out_sync_times.append(np.uint64(tag["time"]))
                    # First ever sync, update the last sync
                    if self._current_sync == 0:
                        self._current_sync = tag["time"]
                        is_overflow = False
                    else:
                        for j in range(n_channels):
                            # number of tags in this window on channel j
                            counts = self.counts_per_channel[j]
                            valid_window = (not is_overflow) and (counts > 1)
                            # If overflow or too few tags, no regression
                            if is_overflow or counts <= 1:
                                fractional_phase = 0.0
                                instantaneous_frequency = 0.0
                            else:
                                # For integer stability, provide an estimate and substract it
                                N_over_f_estimate = self._win_last_edge_time_ps[j] - self._win_first_edge_time_ps[j]

                                if self._estimator_type == 0:  # OMEGA
                                    denominator = counts * counts - 1
                                    numerator = 6 * ((counts - 1) * self._sum_delta_time[j] - 2 * self._sum_i_delta_time[j]) \
                                                - N_over_f_estimate * denominator
                                    N_over_f_offset = numerator / denominator
                                    N_over_f = N_over_f_estimate + N_over_f_offset
                                    instantaneous_frequency = 1e12 * counts / N_over_f

                                    timeoffset_estimate = 2 * self._sum_delta_time[j] - N_over_f_estimate * (counts - 1)
                                    fractional_phase = 1.0 - (
                                        (timeoffset_estimate - N_over_f_offset * (counts - 1)) *
                                        0.5 * instantaneous_frequency * 1e-12 / counts
                                    )

                                elif self._estimator_type == 1:  # PI

                                    instantaneous_frequency = 1e12 * float(counts - 1) / float(N_over_f_estimate)
                                    # fractional phase at sync is 1-fractional phase of the first edge after sync
                                    first_delta_time_ps = float(self._win_first_edge_time_ps[j] - self._current_sync)
                                    fractional_phase = 1.0 - first_delta_time_ps * instantaneous_frequency * 1e-12

                                else:  # LAMBDA
                                    # We store all edge timestamps inside the fitting window:
                                    edge_times_ps = self._edge_times[j]          # List[uint64], absolute times of edges (ps)
                                    n_edges = len(edge_times_ps)

                                    # Lambda frequency: overlapped half-window Pi estimates, combined as total cycles /
                                    # total time. The ratio of sums avoids the mean(1/dt) bias, and the fixed index
                                    # offset keeps the pair selection independent of the timing jitter.
                                    half_span_edges = n_edges // 2               # separation between paired samples
                                    n_overlaps = n_edges - half_span_edges       # number of (k, k+half_span_edges) pairs

                                    if half_span_edges < 2 or n_overlaps < 2:
                                        # too few edges for overlapping half-window estimates
                                        valid_window = False
                                        instantaneous_frequency = 0.0
                                        fractional_phase = 0.0
                                    else:
                                        # each pair (k, k+half_span_edges) spans half_span_edges periods
                                        sum_dt_ps = 0.0
                                        for k in range(n_overlaps):
                                            sum_dt_ps += float(edge_times_ps[k + half_span_edges] - edge_times_ps[k])

                                        if sum_dt_ps <= 0.0:
                                            valid_window = False
                                            instantaneous_frequency = 0.0
                                            fractional_phase = 0.0
                                        else:
                                            instantaneous_frequency = 1e12 * float(half_span_edges * n_overlaps) / sum_dt_ps

                                            period_ps = 1e12 / instantaneous_frequency

                                            # Triangular weights (largest in the middle, smallest at ends)
                                            center = 0.5 * (n_edges - 1)
                                            denom = center if center > 0.0 else 1.0

                                            sum_w = 0.0
                                            sum_w_res = 0.0

                                            for i in range(n_edges):
                                                w = 1.0 - abs(float(i) - center) / denom   # in [0, 1]
                                                t_i_ps = float(edge_times_ps[i] - self._current_sync)  # relative to sync start
                                                residual_ps = t_i_ps - float(i) * period_ps            # ≈ t0 + jitter
                                                sum_w += w
                                                sum_w_res += w * residual_ps

                                            t0_hat_ps = sum_w_res / sum_w if sum_w > 0.0 else 0.0

                                            # Phase at sync: 1 - (time to first edge)/T, wrapped to [0,1)
                                            fractional_phase = 1.0 - (t0_hat_ps / period_ps)
                                            #fractional_phase -= np.floor(fractional_phase)

                            # emit outputs
                            self._out_counts.append(np.uint64(self._current_counts[j]))
                            if not valid_window:
                                self._out_instantaneous_frequency.append(np.nan)
                                self._out_fractional_phase.append(np.nan)
                                self._out_phase.append(np.nan)
                                self._out_is_overflow.append(np.uint8(is_overflow))
                            else:
                                self._out_fractional_phase.append(np.float64(fractional_phase))
                                self._out_phase.append(np.float64(self._current_counts[j] + fractional_phase))
                                self._out_is_overflow.append(np.uint8(is_overflow))
                                self._out_instantaneous_frequency.append(np.float64(instantaneous_frequency))

                            # average frequency computation
                            if (not valid_window) or (not self._is_initialized[j]) or (self._last_sync == 0):
                                self._out_frequency.append(np.float64(np.nan))
                            else:
                                delta_c = float(self._current_counts[j] - self._last_counts[j])
                                delta_f = fractional_phase - self._last_fractional_phase[j]
                                delta_t_s = (self._current_sync - self._last_sync) * 1e-12
                                self._out_frequency.append(np.float64((delta_c + delta_f) / delta_t_s))

                            # ---- save reference state ONLY if valid ----
                            if valid_window:
                                self._last_counts[j] = self._current_counts[j]
                                self._last_fractional_phase[j] = fractional_phase
                                self._is_initialized[j] = True
                            else:
                                # invalidate so next good window doesn't use a poisoned reference
                                self._is_initialized[j] = False

                            # always advance counts for next window
                            self._current_counts[j] = self._cumulative_counts[j]

                            # reset accumulators for next window
                            self._sum_delta_time[j] = 0
                            self._sum_i_delta_time[j] = 0
                            self.counts_per_channel[j] = 0
                            if self._estimator_type == 2:
                                del self._edge_times[j][:]

                        if self._current_sync != 0:
                            # sampling interval smaller than fitting window
                            if (tag['time'] - self._current_sync) <= self.fitting_window:
                                self._bad_window = True
                                break
                        self._last_sync = self._current_sync
                        self._current_sync = tag['time']
                        is_overflow = False
                else:
                    if self._current_sync != 0:
                        # relative time since window start
                        delta_time = tag["time"] - self._current_sync
                        for j in range(n_channels):
                            if self.channels[j] == tag['channel']:
                                # total cycle count increment, also after an overflow: MissedEvents
                                # only account for the tags lost inside the overflow interval
                                self._cumulative_counts[j] += 1
                                # increment accumulators only if inside the fitting window of a valid window
                                if not is_overflow and 0 <= delta_time <= self.fitting_window:
                                    if self.counts_per_channel[j] == 0:
                                        # first in-window edge
                                        self._win_first_edge_time_ps[j] = tag["time"]

                                        if self._estimator_type == 2:
                                            # reset list for new window
                                            del self._edge_times[j][:]

                                    # update last edge on every in-window event
                                    self._win_last_edge_time_ps[j] = tag["time"]
                                    # store for lambda
                                    if self._estimator_type == 2:
                                        self._edge_times[j].append(np.uint64(tag["time"]))

                                    self._sum_i_delta_time[j] += self._sum_delta_time[j]
                                    self._sum_delta_time[j] += delta_time
                                    self.counts_per_channel[j] += 1
                                break

            # keep the overflow state for the next data block
            self._is_overflow = is_overflow


    def __init__(self, tagger, channels, sync_channel,
                 fitting_window, max_windows=0, type="omega"):
        TimeTagger.CustomMeasurement.__init__(self,tagger)

        # Checks
        if not channels:
            raise ValueError("`channels` must contain at least one measurement channel.")
        if any((not isinstance(c, (int, np.integer))) for c in channels):
            raise TypeError("All entries in `channels` must be integers.")

        # no duplicates
        if len(set(channels)) != len(channels):
            duplicates = sorted({c for c in channels if channels.count(c) > 1})
            raise ValueError(f"Duplicate measurement channels not allowed: {duplicates}")

        # sync must be different from every measurement channel
        if sync_channel in channels:
            raise ValueError("`sync_channel` cannot also be in `channels`.")

        # channels to measure
        self.channels = np.array(channels, dtype=np.int32)
        # Number of channels to measure
        self.n_channels = np.uint8(len(self.channels))
        # channel used to trigger windows
        self.sync_channel = np.int32(sync_channel)
        # window length in ps
        self.fitting_window = int(fitting_window)
        # maximum stored windows (0=unlimited)
        self.max_windows = int(max_windows)

        # register both measurement and sync channels
        for ch in channels + [sync_channel]:
            self.register_channel(channel=ch)

        type_map = {"omega": 0, "pi": 1, "lambda": 2}
        if type not in type_map:
            raise ValueError("`type` must be 'omega', 'pi', or lambda.")
        estimator_type = np.uint8(type_map[type])

        self.kernel = self.Kernel(self.channels, self.sync_channel, self.fitting_window, estimator_type)

        self.finalize_init()


    def process(self, incoming_tags, begin_time, end_time):
        self.kernel.push(incoming_tags)




        if self.kernel._bad_window:
            self.kernel._bad_window = False
            raise ValueError(
            f"Fitting window ({self.fitting_window} ps) must be smaller than sync interval. "
            f"Reduce fitting window or slow down sync signal."
    )
        # enforce maximum stored windows (the last sync time opens the next, incomplete window)
        if self.max_windows:
            drop = len(self.kernel._out_sync_times) - 1 - self.max_windows
            if drop > 0:
                del self.kernel._out_sync_times[:drop]
                n_values = drop * len(self.channels)  # the per-window buffers hold one value per channel
                for buf in (
                    self.kernel._out_counts, self.kernel._out_fractional_phase,
                    self.kernel._out_phase, self.kernel._out_frequency,
                    self.kernel._out_instantaneous_frequency, self.kernel._out_is_overflow
                ):
                    del buf[:n_values]

    def getDataObject(self, remove=False):
        """
        Returns a FrequencyCounterData object.

        Parameters
        ----------
        remove : bool, optional
            Controls if the returned data shall be removed from the internal
            buffer (default = False).
        """
        with self.mutex:
            n_chan = len(self.channels)

            # number of *complete* windows
            n_sync_total = len(self.kernel._out_sync_times)
            if n_sync_total <= 1:
                # no complete window yet: return empty arrays, but preserve sync times
                sync_times = np.array(self.kernel._out_sync_times, dtype=np.uint64)

                empty_counts = np.empty((0, n_chan), dtype=np.uint64)
                empty_frac = np.empty((0, n_chan), dtype=np.float64)
                empty_phase = np.empty((0, n_chan), dtype=np.float64)
                empty_freq = np.empty((0, n_chan), dtype=np.float64)
                empty_ifreq = np.empty((0, n_chan), dtype=np.float64)
                empty_oflow = np.empty((0, n_chan), dtype=np.uint8)

                return FrequencyCounterData(
                    sync_times,
                    empty_counts,
                    empty_frac,
                    empty_phase,
                    empty_freq,
                    empty_ifreq,
                    empty_oflow,
                )

            # we always have one extra sync time at the end, which belongs to the
            # *next* (not yet fully known) window
            n_sync = n_sync_total - 1
            n_vals = n_sync * n_chan

            # time axis: keep all sync times (FrequencyCounterData.getTime() uses[:-1])
            sync_times = np.array(self.kernel._out_sync_times, dtype=np.uint64)

            # use only the elements belonging to the fully completed windows
            counts = np.array(self.kernel._out_counts[:n_vals], dtype=np.uint64).reshape(n_sync, n_chan)
            fractional_phase = np.array(
                self.kernel._out_fractional_phase[:n_vals],
                dtype=np.float64,
            ).reshape(n_sync, n_chan)
            phase = counts.astype(np.float64) + fractional_phase
            frequency = np.array(
                self.kernel._out_frequency[:n_vals],
                dtype=np.float64,
            ).reshape(n_sync, n_chan)
            instantaneous_frequency = np.array(
                self.kernel._out_instantaneous_frequency[:n_vals],
                dtype=np.float64,
            ).reshape(n_sync, n_chan)
            is_overflow = np.array(
                self.kernel._out_is_overflow[:n_vals],
                dtype=np.uint8,
            ).reshape(n_sync, n_chan)

            data = FrequencyCounterData(
                sync_times,
                counts,
                fractional_phase,
                phase,
                frequency,
                instantaneous_frequency,
                is_overflow,
            )

            # --- implement the "remove" semantics ---
            if remove:
                # drop the n_sync oldest windows
                #   - for sync times we drop n_sync entries, leaving the last one
                #     as the starting point of the next window
                del self.kernel._out_sync_times[:n_sync]

                for buf in (
                    self.kernel._out_counts,
                    self.kernel._out_fractional_phase,
                    self.kernel._out_phase,
                    self.kernel._out_frequency,
                    self.kernel._out_instantaneous_frequency,
                    self.kernel._out_is_overflow,
                ):
                    del buf[:n_vals]

            return data


class FrequencyCounterData:
    """
    Data container for SyncFrequencyCounter.getDataObject().
    Provides getters for each dataset.
    """
    def __init__(self, times, counts, fraction, phase, frequency, inst_freq, overflow):
        self._times = times
        self._counts = counts
        self._fraction = fraction
        self._phase = phase
        self._frequency = frequency
        self._inst_freq = inst_freq
        self._overflow = overflow

    def getIndex(self):
        return np.arange(len(self._counts[:,0]))

    def getTime(self):
        return self._times[:-1]

    def getPeriodsCount(self):
        return self._counts.T

    def getPeriodsFraction(self):
        return self._fraction.T

    def getPhase(self):
        return self._phase.T

    def getFrequency(self):
        return self._frequency.T

    def getFrequencyInstantaneous(self):
        return self._inst_freq.T

    def getOverflowMask(self):
        return self._overflow.T

if __name__ == '__main__':

    import matplotlib.pyplot as plt

    SIGNAL = 1
    SYNC = 2

    tagger = TimeTagger.createTimeTagger()
    [tagger.setTestSignal(ch, True) for ch in [SIGNAL, SYNC]]
    tagger.setEventDivider(SYNC, 937)

    # In this example the sync is periodic
    # Measure the rate of the Sync channel
    cr = TimeTagger.Countrate(tagger=tagger, channels=[SYNC])
    cr.startFor(1e12)
    cr.waitUntilFinished()
    rate = cr.getData()[0]

    # Compare the FrequencyCounter class with the custom SyncFrequencyCounter
    sm = TimeTagger.SynchronizedMeasurements(tagger=tagger)
    tagger_proxy = sm.getTagger()

    # Use as sampling interval for the FrequencyCounter the period of the sync
    sampling = 1e12//rate
    fc= TimeTagger.FrequencyCounter(tagger=tagger_proxy, channels=[SIGNAL], sampling_interval=sampling, fitting_window=sampling//2)
    sync_fc_omega = SyncFrequencyCounter(tagger=tagger_proxy, channels=[SIGNAL], sync_channel=SYNC, fitting_window=sampling//2)
    sync_fc_pi = SyncFrequencyCounter(tagger=tagger_proxy, channels=[SIGNAL], sync_channel=SYNC, fitting_window=sampling//2, type='pi')
    sync_fc_lambda = SyncFrequencyCounter(tagger=tagger_proxy, channels=[SIGNAL], sync_channel=SYNC, fitting_window=sampling//2, type='lambda')

    DURATION = 20e12
    sm.startFor(DURATION)

    # Plot the instantaneous and averaged frequencies
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    flag = 0
    while sm.isRunning():
        plt.pause(.2)
        ax1.cla(); ax2.cla()
        fc_data = fc.getDataObject()
        sync_fc_data_omega = sync_fc_omega.getDataObject()
        sync_fc_data_pi = sync_fc_pi.getDataObject()
        sync_fc_data_lambda = sync_fc_lambda.getDataObject()

        sampling_times = fc_data.getTime()
        sync_times_omega = sync_fc_data_omega.getTime()
        sync_times_pi = sync_fc_data_pi.getTime()
        sync_times_lambda = sync_fc_data_lambda.getTime()

        ax1.plot((sync_times_pi-sync_times_pi[0])/1e12, sync_fc_data_pi.getFrequencyInstantaneous()[0], marker='o', linewidth=0, color='darkred', label='CUSTOM-π')
        ax1.plot((sync_times_lambda-sync_times_lambda[0])/1e12, sync_fc_data_lambda.getFrequencyInstantaneous()[0], marker='o', linewidth=0, color='darkblue', label='CUSTOM-Λ')
        ax1.plot((sync_times_omega-sync_times_omega[0])/1e12, sync_fc_data_omega.getFrequencyInstantaneous()[0], marker='o', linewidth=0, color='k', label='CUSTOM-Ω')
        ax1.plot(sampling_times/1e12, fc_data.getFrequencyInstantaneous()[0],  marker='o', linewidth=0, label='API-Ω')
        ax1.set_ylabel('Instantaneous Frequency [Hz]')
        ax1.set_xlabel('Time [s]')
        ax1.grid(True)
        ax1.legend(loc="upper right")
        ax1.grid(which='minor', axis='x', linestyle=':')

        ax2.plot((sync_times_pi-sync_times_pi[0])/1e12, sync_fc_data_pi.getFrequency()[0], marker='o', linewidth=0, color='darkred', label='CUSTOM-π')
        ax2.plot((sync_times_lambda-sync_times_lambda[0])/1e12, sync_fc_data_lambda.getFrequency()[0], marker='o', linewidth=0, color='darkblue', label='CUSTOM-Λ')
        ax2.plot((sync_times_omega-sync_times_omega[0])/1e12, sync_fc_data_omega.getFrequency()[0], marker='o', linewidth=0, color='k', label='CUSTOM-Ω')
        ax2.plot(sampling_times/1e12, fc_data.getFrequency()[0], marker='o', linewidth=0, label='API-Ω')
        ax2.set_ylabel('Frequency [Hz]')
        ax2.set_xlabel('Time [s]')
        ax2.grid(True)
        ax2.legend(loc="upper right")
        ax2.grid(which='minor', axis='x', linestyle=':')

        fig.tight_layout()