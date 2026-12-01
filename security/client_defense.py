
"""
SentinelFL - Client Defense Engine
----------------------------------
Security-aware federated learning client validation.

Features:
- Model update norm validation
- Deviation checking
- Trust scores
- Suspicious update rejection
- Automatic client quarantine
- Training client filtering
- Aggregation filtering
- Manual recovery
- Defense statistics and audit logs

NOTE:
This is a heuristic defense simulator. It is not a production-grade
Byzantine-robust aggregation algorithm.
"""

from datetime import datetime, timezone
from math import sqrt, isfinite
from threading import RLock


class ClientDefense:

    def __init__(
        self,
        max_update_norm=50.0,
        max_deviation=30.0,
        min_trust=30.0,
        quarantine_threshold=2,
    ):
        
        self.max_update_norm = float(max_update_norm)
        self.max_deviation = float(max_deviation)
        self.min_trust = float(min_trust)
        self.quarantine_threshold = int(quarantine_threshold)

        self.clients = {}
        self.logs = []
        self._lock = RLock()
        # ======================================================
    # ADAPTIVE THRESHOLD CONFIGURATION
    # ======================================================

    def set_adaptive_thresholds(
        self,
        norm_threshold,
        deviation_threshold,
    ):
        """
        Update norm and deviation thresholds using values
        calculated by the adaptive detection system.

        Existing client trust scores, quarantine status,
        and logs remain untouched.
        """

        norm_threshold = float(norm_threshold)
        deviation_threshold = float(deviation_threshold)

        if not isfinite(norm_threshold) or norm_threshold <= 0:
            raise ValueError(
                "Norm threshold must be a finite positive number."
            )

        if (
            not isfinite(deviation_threshold)
            or deviation_threshold <= 0
        ):
            raise ValueError(
                "Deviation threshold must be a finite positive number."
            )

        with self._lock:

            old_norm = self.max_update_norm
            old_deviation = self.max_deviation

            self.max_update_norm = norm_threshold
            self.max_deviation = deviation_threshold

            self._log(
                "SYSTEM",
                "adaptive_thresholds_updated",
                "Adaptive thresholds applied",
                {
                    "old_norm_threshold": old_norm,
                    "new_norm_threshold": norm_threshold,
                    "old_deviation_threshold": old_deviation,
                    "new_deviation_threshold": deviation_threshold,
                },
            )

            return {
                "old_norm_threshold": old_norm,
                "new_norm_threshold": norm_threshold,
                "old_deviation_threshold": old_deviation,
                "new_deviation_threshold": deviation_threshold,
            }
    # ======================================================
    # UTILITIES
    # ======================================================

    def _now(self):
        return datetime.now(timezone.utc).isoformat()

    def _ensure_client(self, client_id):
        client_id = str(client_id)

        if client_id not in self.clients:
            self.clients[client_id] = {
                "client_id": client_id,
                "trust_score": 100.0,
                "status": "active",
                "suspicious_count": 0,
                "accepted_updates": 0,
                "rejected_updates": 0,
                "quarantine_count": 0,
                "last_reason": None,
                "last_seen": None,
                "last_update_accepted": None,
            }

        return self.clients[client_id]

    def _log(self, client_id, event, reason, details=None):
        self.logs.append({
            "timestamp": self._now(),
            "client_id": str(client_id),
            "event": event,
            "reason": reason,
            "details": details or {},
        })

    @staticmethod
    def _vector_norm(values):
        return sqrt(sum(float(v) ** 2 for v in values))

    @staticmethod
    def _distance(vector_a, vector_b):
        if len(vector_a) != len(vector_b):
            raise ValueError("Model update dimensions do not match.")

        return sqrt(
            sum(
                (float(a) - float(b)) ** 2
                for a, b in zip(vector_a, vector_b)
            )
        )

    # ======================================================
    # UPDATE EVALUATION
    # ======================================================

    def evaluate_update(
        self,
        client_id,
        update,
        reference_update=None,
    ):
        client_id = str(client_id)

        with self._lock:
            client = self._ensure_client(client_id)
            client["last_seen"] = self._now()

            # Quarantined clients cannot submit accepted updates.
            if client["status"] == "quarantined":
                client["rejected_updates"] += 1
                client["last_update_accepted"] = False

                result = {
                    "client_id": client_id,
                    "accepted": False,
                    "status": "quarantined",
                    "trust_score": client["trust_score"],
                    "reasons": ["Client is quarantined"],
                    "update_norm": None,
                    "deviation": None,
                }

                self._log(
                    client_id,
                    "update_rejected",
                    "Client is quarantined",
                )

                return result

            reasons = []
            update_norm = None
            deviation = None

            # ----------------------------------------------
            # Validate update
            # ----------------------------------------------

            try:
                update = [float(v) for v in update]

                if not update:
                    raise ValueError("Empty model update")

            except (TypeError, ValueError):
                reasons.append("Invalid or empty model update")
                update = []

            # ----------------------------------------------
            # Norm validation
            # ----------------------------------------------

            if update:
                update_norm = self._vector_norm(update)

                if update_norm > self.max_update_norm:
                    reasons.append("Update norm exceeds threshold")

            # ----------------------------------------------
            # Deviation validation
            # ----------------------------------------------

            if update and reference_update is not None:
                try:
                    reference_update = [
                        float(v) for v in reference_update
                    ]

                    deviation = self._distance(
                        update,
                        reference_update,
                    )

                    if deviation > self.max_deviation:
                        reasons.append(
                            "Update deviation exceeds threshold"
                        )

                except (TypeError, ValueError):
                    reasons.append(
                        "Invalid reference update or dimension mismatch"
                    )

            # ----------------------------------------------
            # Accept / reject update
            # ----------------------------------------------

            suspicious = len(reasons) > 0

            if suspicious:
                client["suspicious_count"] += 1
                client["rejected_updates"] += 1

                client["last_update_accepted"] = False

                client["trust_score"] = max(
                    0.0,
                    client["trust_score"] - 20.0,
                )

                client["last_reason"] = "; ".join(reasons)

                self._log(
                    client_id,
                    "suspicious_update",
                    "; ".join(reasons),
                    {
                        "update_norm": update_norm,
                        "deviation": deviation,
                    },
                )

            else:
                client["accepted_updates"] += 1
                client["last_update_accepted"] = True

                client["trust_score"] = min(
                    100.0,
                    client["trust_score"] + 2.0,
                )

                client["last_reason"] = None

                self._log(
                    client_id,
                    "update_accepted",
                    "Update passed heuristic checks",
                    {
                        "update_norm": update_norm,
                        "deviation": deviation,
                    },
                )

            # ----------------------------------------------
            # Quarantine
            # ----------------------------------------------

            if (
                client["suspicious_count"]
                >= self.quarantine_threshold
                or client["trust_score"] < self.min_trust
            ):
                self._quarantine(
                    client,
                    "Repeated suspicious updates or low trust",
                )

            accepted = (
                not suspicious
                and client["status"] == "active"
            )

            return {
                "client_id": client_id,
                "accepted": accepted,
                "status": client["status"],
                "trust_score": round(
                    client["trust_score"], 2
                ),
                "reasons": reasons,
                "update_norm": (
                    round(update_norm, 6)
                    if update_norm is not None
                    else None
                ),
                "deviation": (
                    round(deviation, 6)
                    if deviation is not None
                    else None
                ),
            }

    # ======================================================
    # QUARANTINE
    # ======================================================

    def _quarantine(self, client, reason):
        if client["status"] == "quarantined":
            return

        client["status"] = "quarantined"
        client["quarantine_count"] += 1
        client["last_reason"] = reason

        self._log(
            client["client_id"],
            "client_quarantined",
            reason,
        )

    def quarantine_client(
        self,
        client_id,
        reason="Manual quarantine",
    ):
        with self._lock:
            client = self._ensure_client(client_id)

            self._quarantine(client, reason)

            return dict(client)

    # ======================================================
    # TRAINING CLIENT FILTER
    # ======================================================

    def filter_training_clients(self, client_ids):
        """
        Only active clients with sufficient trust are eligible
        for local training.
        """

        with self._lock:
            eligible = []
            blocked = []

            for client_id in client_ids:
                client_id = str(client_id)
                state = self._ensure_client(client_id)

                if (
                    state["status"] == "active"
                    and state["trust_score"] >= self.min_trust
                ):
                    eligible.append(client_id)
                else:
                    blocked.append(client_id)

            return {
                "eligible": eligible,
                "blocked": blocked,
            }

    # ======================================================
    # AGGREGATION FILTER
    # ======================================================

    def filter_aggregation_updates(self, updates):
        """
        Excludes quarantined clients, clients below the trust
        threshold, and clients whose latest update was rejected.

        updates:
            {
                "client_1": [0.1, 0.2],
                "client_2": [0.3, 0.4]
            }
        """

        with self._lock:
            accepted = {}
            excluded = {}

            for client_id, update in updates.items():
                client_id = str(client_id)
                state = self._ensure_client(client_id)

                if state["status"] != "active":
                    excluded[client_id] = "Client quarantined"
                    continue

                if state["trust_score"] < self.min_trust:
                    excluded[client_id] = "Trust score below threshold"
                    continue

                if state.get("last_update_accepted") is False:
                    excluded[client_id] = "Last model update rejected"
                    continue

                accepted[client_id] = update

            return {
                "accepted": accepted,
                "excluded": excluded,
            }

    # ======================================================
    # CLIENT RECOVERY
    # ======================================================

    def recover_client(self, client_id):
        """
        Manual recovery of a quarantined client.

        Historical logs and counters are preserved.
        """

        with self._lock:
            client = self._ensure_client(client_id)

            client["status"] = "active"
            client["trust_score"] = 60.0
            client["suspicious_count"] = 0
            client["last_reason"] = None
            client["last_update_accepted"] = None

            self._log(
                client_id,
                "client_recovered",
                "Manual client recovery",
            )

            return dict(client)

    # ======================================================
    # CLIENT INFORMATION
    # ======================================================

    def get_clients(self):
        with self._lock:
            return [
                dict(client)
                for client in self.clients.values()
            ]

    # ======================================================
    # STATISTICS
    # ======================================================

    def get_statistics(self):
        with self._lock:
            total = len(self.clients)

            active = sum(
                1
                for client in self.clients.values()
                if client["status"] == "active"
            )

            quarantined = sum(
                1
                for client in self.clients.values()
                if client["status"] == "quarantined"
            )

            accepted = sum(
                client["accepted_updates"]
                for client in self.clients.values()
            )

            rejected = sum(
                client["rejected_updates"]
                for client in self.clients.values()
            )

            average_trust = (
                sum(
                    client["trust_score"]
                    for client in self.clients.values()
                ) / total
                if total else 0
            )

            return {
                "total_clients": total,
                "active_clients": active,
                "quarantined_clients": quarantined,
                "accepted_updates": accepted,
                "rejected_updates": rejected,
                "average_trust": round(
                    average_trust, 2
                ),
            }

    # ======================================================
    # LOGS
    # ======================================================

    def get_logs(self, limit=100):
        with self._lock:
            limit = max(1, int(limit))
            return list(reversed(self.logs[-limit:]))
