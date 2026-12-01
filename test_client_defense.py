
"""
SentinelFL Client Defense Test

Tests:
1. Normal client update acceptance
2. Malicious update rejection
3. Trust score changes
4. Aggregation filtering
5. Automatic quarantine
6. Training exclusion
7. Client recovery
8. Recovery after a clean update
"""

from security.client_defense import ClientDefense


def print_section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():

    defense = ClientDefense(
        max_update_norm=50,
        max_deviation=30,
        min_trust=30,
        quarantine_threshold=2,
    )

    normal_clients = [
        "client_1",
        "client_2",
        "client_3",
        "client_4",
    ]

    malicious_client = "client_5"

    # ------------------------------------------------------
    # 1. NORMAL CLIENTS
    # ------------------------------------------------------

    print_section("TEST 1: NORMAL CLIENT UPDATES")

    normal_update = [0.10, 0.20, 0.15]

    for client_id in normal_clients:

        result = defense.evaluate_update(
            client_id=client_id,
            update=normal_update,
            reference_update=[0.10, 0.15, 0.10],
        )

        print(client_id, result)

        assert result["accepted"] is True, (
            f"{client_id} should have been accepted"
        )

    # ------------------------------------------------------
    # 2. MALICIOUS CLIENT - FIRST ATTEMPT
    # ------------------------------------------------------

    print_section("TEST 2: MALICIOUS UPDATE - FIRST ATTEMPT")

    malicious_update = [100.0, 100.0, 100.0]

    result_1 = defense.evaluate_update(
        client_id=malicious_client,
        update=malicious_update,
        reference_update=[0.10, 0.15, 0.10],
    )

    print(result_1)

    assert result_1["accepted"] is False
    assert result_1["status"] == "active"

    # ------------------------------------------------------
    # 3. AGGREGATION FILTER AFTER REJECTION
    # ------------------------------------------------------

    print_section("TEST 3: REJECTED UPDATE AGGREGATION CHECK")

    candidate_updates = {
        "client_1": [0.1, 0.2, 0.15],
        "client_2": [0.2, 0.1, 0.15],
        "client_3": [0.15, 0.2, 0.1],
        "client_4": [0.1, 0.15, 0.2],
        "client_5": malicious_update,
    }

    aggregation_result = defense.filter_aggregation_updates(
        candidate_updates
    )

    print("Accepted clients:")
    print(list(aggregation_result["accepted"].keys()))

    print("\nExcluded clients:")
    print(aggregation_result["excluded"])

    assert malicious_client not in aggregation_result["accepted"]

    # ------------------------------------------------------
    # 4. MALICIOUS CLIENT - SECOND ATTEMPT
    # ------------------------------------------------------

    print_section("TEST 4: AUTOMATIC QUARANTINE")

    result_2 = defense.evaluate_update(
        client_id=malicious_client,
        update=malicious_update,
        reference_update=[0.10, 0.15, 0.10],
    )

    print(result_2)

    assert result_2["status"] == "quarantined"
    assert result_2["accepted"] is False

    # ------------------------------------------------------
    # 5. TRAINING CLIENT FILTER
    # ------------------------------------------------------

    print_section("TEST 5: TRAINING CLIENT FILTER")

    training_result = defense.filter_training_clients(
        normal_clients + [malicious_client]
    )

    print("Eligible clients:")
    print(training_result["eligible"])

    print("\nBlocked clients:")
    print(training_result["blocked"])

    assert malicious_client not in training_result["eligible"]
    assert malicious_client in training_result["blocked"]

    # ------------------------------------------------------
    # 6. AGGREGATION FILTER AFTER QUARANTINE
    # ------------------------------------------------------

    print_section("TEST 6: QUARANTINED CLIENT AGGREGATION CHECK")

    aggregation_result = defense.filter_aggregation_updates(
        candidate_updates
    )

    print("Accepted:")
    print(list(aggregation_result["accepted"].keys()))

    print("\nExcluded:")
    print(aggregation_result["excluded"])

    assert malicious_client not in aggregation_result["accepted"]

    # ------------------------------------------------------
    # 7. RECOVERY
    # ------------------------------------------------------

    print_section("TEST 7: MANUAL RECOVERY")

    recovery_result = defense.recover_client(
        malicious_client
    )

    print(recovery_result)

    assert recovery_result["status"] == "active"

    # ------------------------------------------------------
    # 8. CLEAN UPDATE AFTER RECOVERY
    # ------------------------------------------------------

    print_section("TEST 8: CLEAN UPDATE AFTER RECOVERY")

    clean_result = defense.evaluate_update(
        client_id=malicious_client,
        update=[0.10, 0.20, 0.15],
        reference_update=[0.10, 0.15, 0.10],
    )

    print(clean_result)

    assert clean_result["accepted"] is True

    # ------------------------------------------------------
    # 9. FINAL STATISTICS
    # ------------------------------------------------------

    print_section("FINAL DEFENSE STATISTICS")

    print(defense.get_statistics())

    print_section("CLIENT STATUS")

    for client in defense.get_clients():
        print(client)

    print_section("DEFENSE LOGS")

    for log in defense.get_logs():
        print(log)

    print_section("ALL TESTS PASSED")

    print(
        "Client defense engine passed all test cases."
    )


if __name__ == "__main__":
    main()
