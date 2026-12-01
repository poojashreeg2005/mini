
// SentinelFL experiment snapshot
// Dashboard visualization data

window.PROJECT_DATA = {

    // ==============================
    // PROJECT INFORMATION
    // ==============================

    project: {
        name: "SentinelFL",
        subtitle: "Federated IoT Intrusion Detection",
        type: "Research Simulation",
        aggregation: "FedAvg",
        clients: 5,
        rounds: 5
    },


    // ==============================
    // DATASET
    // ==============================

    dataset: {

        training_samples: 77057,
        independent_test_samples: 19266,

        features: 37,
        classes: 2,

        benign: 39960,
        ddos: 37097,

        benign_percentage: 51.858,
        ddos_percentage: 48.142

    },


    // ==============================
    // CENTRALIZED MODELS
    // ==============================

    centralized: {

        random_forest: {

            accuracy: 99.9948,
            precision: 100.0000,
            recall: 99.9892,
            f1: 99.9946,

            false_positive: 0,
            false_negative: 1

        },


        neural_network: {

            accuracy: 99.9740,
            precision: 99.9700,
            recall: 99.9784,
            f1: 99.9730,

            false_positive_rate: 0.0300,
            false_negative_rate: 0.0216

        }

    },


    // ==============================
    // FEDERATED MODEL
    // ==============================

    federated: {

        algorithm: "FedAvg",

        clients: 5,
        rounds: 5,
        local_epochs: 2,

        input_features: 37,
        hidden_units: 32,

        parameters: 1249,

        model_payload_bytes: 4996,
        model_payload_kib: 4.8789,

        accuracy: 99.8962,
        precision: 100.0000,
        recall: 99.7844,
        f1: 99.8921,

        false_positive_rate: 0.1617,
        false_negative_rate: 0.1617,

        training_loss: 0.022337

    },


    // ==============================
    // CLIENT DISTRIBUTION
    // ==============================

    clients: [

        {
            name: "Smart Home",
            rows: 19702,
            benign: 17891,
            ddos: 1811,
            benign_percentage: 90.81,
            ddos_percentage: 9.19
        },

        {
            name: "Smart Campus",
            rows: 13761,
            benign: 10169,
            ddos: 3592,
            benign_percentage: 73.90,
            ddos_percentage: 26.10
        },

        {
            name: "Industrial IoT",
            rows: 11636,
            benign: 6032,
            ddos: 5604,
            benign_percentage: 51.84,
            ddos_percentage: 48.16
        },

        {
            name: "Healthcare IoT",
            rows: 13238,
            benign: 3865,
            ddos: 9373,
            benign_percentage: 29.20,
            ddos_percentage: 70.80
        },

        {
            name: "Smart City",
            rows: 18720,
            benign: 2003,
            ddos: 16717,
            benign_percentage: 10.70,
            ddos_percentage: 89.30
        }

    ],


    // ==============================
    // IID EXPERIMENT
    // ==============================

    iid: {

        accuracy: [
            99.0462,
            99.7405,
            99.8637,
            99.8962,
            99.8962
        ],

        f1: 99.8922,
        loss: 0.025165

    },


    // ==============================
    // NON-IID EXPERIMENT
    // ==============================

    non_iid: {

        accuracy: [
            98.7672,
            99.6042,
            99.8443,
            99.8702,
            99.8962
        ],

        f1: 99.8921,
        loss: 0.029454

    },


    // ==============================
    // IID WITHOUT NUMBER FEATURE
    // ==============================

    iid_without_number: {

        accuracy: 99.1500,
        precision: 98.6517,
        recall: 99.5957,
        f1: 99.1215,

        specificity: 98.7362,
        false_positive_rate: 1.2638,
        false_negative_rate: 0.4043,

        loss: 0.053222

    },


    // ==============================
    // NON-IID WITHOUT NUMBER FEATURE
    // ==============================

    non_iid_without_number: {

        accuracy: 99.1111,
        precision: 98.5857,
        recall: 99.5822,
        f1: 99.0815,

        specificity: 98.6737,
        false_positive_rate: 1.3263,
        false_negative_rate: 0.4178,

        loss: 0.060508

    },


    // ==============================
    // ENERGY SIMULATION
    // ==============================

    energy: {

        standard: {

            total: 75.00,
            participations: 25,

            rounds: [
                15,
                15,
                15,
                15,
                15
            ]

        },


        energy_aware: {

            total: 50.70,
            participations: 15,

            rounds: [
                10.3,
                10.3,
                10.3,
                10.3,
                9.5
            ]

        },


        reduction_percentage: 32.40

    },


    // ==============================
    // COMMUNICATION ANALYSIS
    // ==============================

    communication: {

        model_parameters: 1249,

        payload_bytes: 4996,

        upload_per_round_bytes: 24980,

        download_per_round_bytes: 24980,

        total_upload_bytes: 124900,

        total_download_bytes: 124900,

        total_communication_bytes: 249800,

        rounds: 5,

        clients: 5

    },


    // ==============================
    // COMPUTATION ANALYSIS
    // ==============================

    computation: {

        local_updates_per_round: 1208,

        total_local_updates: 6040,

        estimated_round_seconds: 0.4623,

        estimated_total_seconds: 2.3114,

        measurements: {

            smart_home: 0.1347,

            smart_campus: 0.0769,

            industrial_iot: 0.0590,

            healthcare_iot: 0.0734,

            smart_city: 0.1183

        }

    },


    // ==============================
    // SECURITY STATUS
    // ==============================

    security: {

        update_clipping: "Prototype",

        poisoning_simulation: "Separate prototype",

        secure_aggregation: false,

        differential_privacy: false,

        defense_evaluation: "Not completed"

    }

};
