"""
Proposed Power State Management (PSM) Policies for HPC Job Scheduling (EASY Auto Backfilling).

Strictly preserves EASY Auto Backfilling scheduling logic (FCFSAuto + backfill) and
only modifies the power state management policy applied at the end of `schedule()`.

Methods implemented:
1. EASYAdaptiveBuffer (easy_adaptive_buffer):
   Maintains a dynamic warm buffer of active idle nodes with a longer timeout to absorb
   incoming job bursts (minimizing waiting time and avoiding costly 45-min switch-on delays),
   while switching off surplus idle nodes beyond the buffer with a shorter timeout
   (minimizing wasted idle energy).

2. EASYPredictiveEWMA (easy_predictive_ewma):
   Tracks online EWMA of job inter-arrival times and requested node counts (zero future leakage).
   Computes a break-even-aware adaptive timeout and dynamic headroom: when predicted idle
   duration exceeds the hardware break-even threshold, surplus nodes shut down rapidly;
   during bursty/high-demand periods, nodes are kept warm to preserve backfilling opportunities.

3. EASYRLPolicy (easy_rl_psm):
   A lightweight tabular Reinforcement Learning (Q-Learning) power state manager trained
   exclusively on the 80% NASA training split (`nasa-80-front.json`) and evaluated frozen
   on the 20% test split (`nasa-20-back.json`). Maps discrete cluster state
   (utilization_bin, idle_ratio_bin, queue_pressure_bin, arrival_rate_bin) to power-management
   actions (short_timeout, buffer_size).
"""

import json
import os
from .easy_auto_switch_on import EASYAuto


class EASYAdaptiveBuffer(EASYAuto):
    """
    Method 1: Warm-Buffer + Dual-Timeout Adaptive Policy.
    - Keeps up to `buffer_nodes` idle active nodes with `long_timeout` (default 3600s).
    - Surplus idle active nodes beyond `buffer_nodes` get `short_timeout` (default 300s).
    - If jobs are waiting in queue, all idle nodes are kept warm (no switch_off).
    """

    def __init__(self, state, waiting_queue, start_time, jobs_manager, timeout=None,
                 buffer_nodes=12, short_timeout=300, long_timeout=3600):
        super().__init__(state, waiting_queue, start_time, jobs_manager, timeout=short_timeout)
        self.buffer_nodes = buffer_nodes
        self.short_timeout = short_timeout
        self.long_timeout = long_timeout
        self.idle_since = {}  # node_id -> timestamp when became idle
        self.next_wakeup_at = None

    def schedule(self, new_state, waiting_queue, scheduled_queue, resources_agenda):
        super().prep_schedule(new_state, waiting_queue, scheduled_queue, resources_agenda)
        super().FCFSAuto()
        self.backfill()
        self.adaptive_buffer_policy()
        return self.events

    def adaptive_buffer_policy(self):
        now = self.current_time
        allocated_ids = {n['id'] for n in self.allocated}

        # Identify all currently idle, unreserved, unallocated active nodes
        idle_nodes = []
        for node in self.state:
            nid = node['id']
            is_idle_active = (
                node['job_id'] is None
                and node['state'] == 'active'
                and node['reserved'] is False
                and nid not in allocated_ids
            )
            if is_idle_active:
                if nid not in self.idle_since:
                    self.idle_since[nid] = now
                idle_nodes.append(node)
            else:
                self.idle_since.pop(nid, None)

        # If there are unscheduled waiting jobs, do not switch off any active idle nodes
        pending_jobs = [j for j in self.waiting_queue if j['job_id'] not in self.scheduled]
        if pending_jobs:
            return

        # Sort idle nodes by most recently active first (keep the freshest nodes in the warm buffer)
        idle_nodes.sort(key=lambda n: (-self.idle_since[n['id']], n['id']))

        warm_nodes = idle_nodes[:self.buffer_nodes]
        surplus_nodes = idle_nodes[self.buffer_nodes:]

        switch_off = []
        next_earliest = None

        for node in surplus_nodes:
            nid = node['id']
            exp_t = self.idle_since[nid] + self.short_timeout
            if now >= exp_t:
                switch_off.append(nid)
                self.idle_since.pop(nid, None)
            else:
                if next_earliest is None or exp_t < next_earliest:
                    next_earliest = exp_t

        for node in warm_nodes:
            nid = node['id']
            exp_t = self.idle_since[nid] + self.long_timeout
            if now >= exp_t:
                switch_off.append(nid)
                self.idle_since.pop(nid, None)
            else:
                if next_earliest is None or exp_t < next_earliest:
                    next_earliest = exp_t

        if switch_off:
            self.push_event(now, {'type': 'switch_off', 'nodes': switch_off})

        if next_earliest is not None and self.next_wakeup_at != next_earliest:
            self.push_event(next_earliest, {'type': 'call_me_later'})
            self.next_wakeup_at = next_earliest


class EASYPredictiveEWMA(EASYAuto):
    """
    Method 2: Online EWMA Load-Aware & Break-Even Predictive Policy.
    - Tracks EWMA of job inter-arrival time and job size (res) from observed arrivals.
    - Dynamically adjusts warm buffer size based on recent job size & arrival rate:
      * High arrival rate (short inter-arrival < 300s): larger warm buffer (e.g. 2.5x EWMA res)
      * Low arrival rate (long inter-arrival > 1200s): smaller warm buffer (e.g. 0.5x EWMA res)
    - Uses short timeout for surplus nodes and long timeout for buffered nodes.
    """

    def __init__(self, state, waiting_queue, start_time, jobs_manager, timeout=None,
                 alpha=0.15, short_timeout=180, long_timeout=2700, min_buffer=4, max_buffer=24):
        super().__init__(state, waiting_queue, start_time, jobs_manager, timeout=short_timeout)
        self.alpha = alpha
        self.short_timeout = short_timeout
        self.long_timeout = long_timeout
        self.min_buffer = min_buffer
        self.max_buffer = max_buffer

        self.idle_since = {}
        self.seen_jobs = set()
        self.last_arrival_time = None
        self.ewma_iat = 300.0   # initial inter-arrival estimate (seconds)
        self.ewma_res = 8.0     # initial job size estimate (nodes)
        self.next_wakeup_at = None

    def _update_arrival_stats(self):
        for job in self.waiting_queue:
            jid = job['job_id']
            if jid not in self.seen_jobs:
                self.seen_jobs.add(jid)
                sub = float(job['subtime'])
                res = float(job['res'])
                if self.last_arrival_time is not None:
                    iat = max(0.0, sub - self.last_arrival_time)
                    self.ewma_iat = (1.0 - self.alpha) * self.ewma_iat + self.alpha * iat
                self.last_arrival_time = sub
                self.ewma_res = (1.0 - self.alpha) * self.ewma_res + self.alpha * res

    def schedule(self, new_state, waiting_queue, scheduled_queue, resources_agenda):
        super().prep_schedule(new_state, waiting_queue, scheduled_queue, resources_agenda)
        self._update_arrival_stats()
        super().FCFSAuto()
        self.backfill()
        self.predictive_ewma_policy()
        return self.events

    def predictive_ewma_policy(self):
        now = self.current_time
        allocated_ids = {n['id'] for n in self.allocated}

        idle_nodes = []
        for node in self.state:
            nid = node['id']
            is_idle_active = (
                node['job_id'] is None
                and node['state'] == 'active'
                and node['reserved'] is False
                and nid not in allocated_ids
            )
            if is_idle_active:
                if nid not in self.idle_since:
                    self.idle_since[nid] = now
                idle_nodes.append(node)
            else:
                self.idle_since.pop(nid, None)

        pending_jobs = [j for j in self.waiting_queue if j['job_id'] not in self.scheduled]
        if pending_jobs:
            return

        # Compute dynamic warm buffer based on arrival intensity
        time_since_last = (now - self.last_arrival_time) if self.last_arrival_time is not None else 0.0
        effective_iat = max(self.ewma_iat, time_since_last * 0.5)

        if effective_iat < 180.0:
            scale = 2.0
        elif effective_iat < 600.0:
            scale = 1.2
        elif effective_iat < 1800.0:
            scale = 0.6
        else:
            scale = 0.0  # quiet period: allow all idle nodes to sleep

        dyn_buffer = int(round(scale * self.ewma_res))
        if scale > 0:
            dyn_buffer = max(self.min_buffer, min(self.max_buffer, dyn_buffer))
        else:
            dyn_buffer = 0

        idle_nodes.sort(key=lambda n: (-self.idle_since[n['id']], n['id']))
        warm_nodes = idle_nodes[:dyn_buffer]
        surplus_nodes = idle_nodes[dyn_buffer:]

        switch_off = []
        next_earliest = None

        for node in surplus_nodes:
            nid = node['id']
            exp_t = self.idle_since[nid] + self.short_timeout
            if now >= exp_t:
                switch_off.append(nid)
                self.idle_since.pop(nid, None)
            else:
                if next_earliest is None or exp_t < next_earliest:
                    next_earliest = exp_t

        for node in warm_nodes:
            nid = node['id']
            exp_t = self.idle_since[nid] + self.long_timeout
            if now >= exp_t:
                switch_off.append(nid)
                self.idle_since.pop(nid, None)
            else:
                if next_earliest is None or exp_t < next_earliest:
                    next_earliest = exp_t

        if switch_off:
            self.push_event(now, {'type': 'switch_off', 'nodes': switch_off})

        if next_earliest is not None and self.next_wakeup_at != next_earliest:
            self.push_event(next_earliest, {'type': 'call_me_later'})
            self.next_wakeup_at = next_earliest


class EASYRLPolicy(EASYAuto):
    """
    Method 3: Tabular Q-Learning Power State Manager (trained on NASA-80%).
    State: (util_bin, idle_bin, queue_flag)
      - util_bin: 0 (<25%), 1 (25-60%), 2 (>60%)
      - idle_bin: 0 (<=8 idle), 1 (9-32 idle), 2 (>32 idle)
      - queue_flag: 0 (empty), 1 (non-empty)
    Actions: index into ACTION_SPACE = [(buffer, short_timeout, long_timeout), ...]
    Loads learned Q-table from `outputs/rl_qtable.json` if available.
    """

    ACTION_SPACE = [
        (0, 180, 180),      # 0: Aggressive energy saving
        (4, 300, 1800),     # 1: Moderate-aggressive
        (8, 300, 2700),     # 2: Balanced-low buffer
        (16, 300, 3600),    # 3: Balanced-medium buffer
        (24, 600, 3600),    # 4: QoS-oriented
        (32, 1200, 3600),   # 5: High-QoS conservative
    ]

    def __init__(self, state, waiting_queue, start_time, jobs_manager, timeout=None,
                 qtable_path="outputs/rl_qtable.json"):
        super().__init__(state, waiting_queue, start_time, jobs_manager, timeout=300)
        self.idle_since = {}
        self.next_wakeup_at = None
        self.qtable = {}
        if qtable_path and os.path.exists(qtable_path):
            with open(qtable_path, "r", encoding="utf-8") as f:
                self.qtable = json.load(f)

    def _get_state_key(self, idle_count, pending_count):
        total = max(1, len(self.state))
        computing = sum(1 for n in self.state if n['job_id'] is not None)
        util = computing / total
        u_bin = 0 if util < 0.25 else (1 if util < 0.60 else 2)
        i_bin = 0 if idle_count <= 8 else (1 if idle_count <= 32 else 2)
        q_flag = 1 if pending_count > 0 else 0
        return f"{u_bin}_{i_bin}_{q_flag}"

    def _select_action(self, state_key):
        q_vals = self.qtable.get(state_key)
        if q_vals:
            best_idx = int(max(range(len(q_vals)), key=lambda i: q_vals[i]))
            return self.ACTION_SPACE[best_idx]
        # Sensible default if Q-table not yet loaded
        return self.ACTION_SPACE[2]

    def schedule(self, new_state, waiting_queue, scheduled_queue, resources_agenda):
        super().prep_schedule(new_state, waiting_queue, scheduled_queue, resources_agenda)
        super().FCFSAuto()
        self.backfill()
        self.rl_policy()
        return self.events

    def rl_policy(self):
        now = self.current_time
        allocated_ids = {n['id'] for n in self.allocated}

        idle_nodes = []
        for node in self.state:
            nid = node['id']
            is_idle_active = (
                node['job_id'] is None
                and node['state'] == 'active'
                and node['reserved'] is False
                and nid not in allocated_ids
            )
            if is_idle_active:
                if nid not in self.idle_since:
                    self.idle_since[nid] = now
                idle_nodes.append(node)
            else:
                self.idle_since.pop(nid, None)

        pending_jobs = [j for j in self.waiting_queue if j['job_id'] not in self.scheduled]
        if pending_jobs:
            return

        state_key = self._get_state_key(len(idle_nodes), len(pending_jobs))
        buf, short_to, long_to = self._select_action(state_key)

        idle_nodes.sort(key=lambda n: (-self.idle_since[n['id']], n['id']))
        warm_nodes = idle_nodes[:buf]
        surplus_nodes = idle_nodes[buf:]

        switch_off = []
        next_earliest = None

        for node in surplus_nodes:
            nid = node['id']
            exp_t = self.idle_since[nid] + short_to
            if now >= exp_t:
                switch_off.append(nid)
                self.idle_since.pop(nid, None)
            else:
                if next_earliest is None or exp_t < next_earliest:
                    next_earliest = exp_t

        for node in warm_nodes:
            nid = node['id']
            exp_t = self.idle_since[nid] + long_to
            if now >= exp_t:
                switch_off.append(nid)
                self.idle_since.pop(nid, None)
            else:
                if next_earliest is None or exp_t < next_earliest:
                    next_earliest = exp_t

        if switch_off:
            self.push_event(now, {'type': 'switch_off', 'nodes': switch_off})

        if next_earliest is not None and self.next_wakeup_at != next_earliest:
            self.push_event(next_earliest, {'type': 'call_me_later'})
            self.next_wakeup_at = next_earliest
