import os
import sys

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from security.client_defense import ClientDefense


print("=" * 65)
print("SENTINELFL ADAPTIVE DEFENSE CONFIGURATION TEST")
print("=" * 65)

# --------------------------------------------------
# 1. CREATE DEFENSE
# --------------------------------------------------

defense = ClientDefense()

print("\n1. INITIAL THRESHOLDS")

print("Norm:", defense.max_update_norm)
print("Deviation:", defense.max_deviation)

# --------------------------------------------------
# 2. APPLY ADAPTIVE THRESHOLDS
# --------------------------------------------------

print("\n2. APPLY ADAPTIVE THRESHOLDS")

result = defense.set_adaptive_thresholds(
    norm_threshold=1.149793816815067,
    deviation_threshold=0.8517237294716377,
)

print(result)

# --------------------------------------------------
# 3. VERIFY THRESHOLDS
# --------------------------------------------------

print("\n3. VERIFY UPDATED THRESHOLDS")

assert abs(
    defense.max_update_norm - 1.149793816815067
) < 1e-9

assert abs(
    defense.max_deviation - 0.8517237294716377
) < 1e-9

print("Norm threshold updated successfully.")
print("Deviation threshold updated successfully.")

# --------------------------------------------------
# 4. VERIFY CLEAN UPDATE
# --------------------------------------------------

print("\n4. TEST CLEAN UPDATE")

clean_update = [0.1, 0.2, 0.3, 0.4]

clean_result = defense.evaluate_update(
    client_id="clean_client",
    update=clean_update,
    reference_update=[0.1, 0.2, 0.3, 0.4],
)

print(clean_result)

assert clean_result["accepted"] is True

# --------------------------------------------------
# 5. VERIFY SUSPICIOUS UPDATE REJECTION
# --------------------------------------------------

print("\n5. TEST SUSPICIOUS UPDATE")

suspicious_update = [10.0, 20.0, 30.0, 40.0]

suspicious_result = defense.evaluate_update(
    client_id="attacker",
    update=suspicious_update,
    reference_update=clean_update,
)

print(suspicious_result)

assert suspicious_result["accepted"] is False

# --------------------------------------------------
# 6. VERIFY QUARANTINE
# --------------------------------------------------

print("\n6. TEST REPEATED SUSPICIOUS UPDATES")

second_result = defense.evaluate_update(
    client_id="attacker",
    update=suspicious_update,
    reference_update=clean_update,
)

print(second_result)

assert second_result["status"] == "quarantined"

# --------------------------------------------------
# 7. VERIFY STATISTICS
# --------------------------------------------------

print("\n7. DEFENSE STATISTICS")

print(defense.get_statistics())

# --------------------------------------------------
# 8. VERIFY LOGGING
# --------------------------------------------------

print("\n8. RECENT LOGS")

for log in defense.get_logs(limit=10):
    print(log)

print("\n" + "=" * 65)
print("ADAPTIVE DEFENSE CONFIGURATION TEST PASSED")
print("=" * 65)