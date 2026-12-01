
// ==========================================================
// SENTINELFL - COMPLETE FRONTEND JAVASCRIPT
// Navigation, charts, federated simulation, security,
// interactive IoT traffic, ML inference and database history
// ==========================================================

document.addEventListener("DOMContentLoaded", () => {

    // ======================================================
    // 1. UTILITIES
    // ======================================================

    const $ = (id) => document.getElementById(id);

    const setText = (id, value) => {
        const el = $(id);
        if (el) el.textContent = value;
    };

    const numberFormat = (num) =>
        Number(num).toLocaleString("en-IN");

    const wait = (ms) =>
        new Promise(resolve => setTimeout(resolve, ms));


    // ======================================================
    // 2. PAGE NAVIGATION
    // ======================================================

    const pageNames = {
        overview: "Overview",
        data: "Data laboratory",
        federated: "Federated learning",
        energy: "Energy intelligence",
        security: "Security center",
        iot: "IoT environment"
    };

    function showPage(pageName) {

        if (!pageNames[pageName]) return;

        document.querySelectorAll(".page").forEach(page => {
            page.classList.remove("active");
        });

        const target = $(`page-${pageName}`);

        if (target) {
            target.classList.add("active");
        }

        document.querySelectorAll(".nav-item").forEach(button => {
            button.classList.toggle(
                "active",
                button.dataset.page === pageName
            );
        });

        setText("currentLabel", pageNames[pageName]);

        if (pageName === "iot") {
            startSensorUpdates();
        } else {
            stopSensorUpdates();
        }

        window.scrollTo({
            top: 0,
            behavior: "smooth"
        });

        setTimeout(drawAllCharts, 150);
    }

    document.querySelectorAll(".nav-item[data-page]").forEach(button => {
        button.addEventListener("click", () => {
            showPage(button.dataset.page);
        });
    });

    document.querySelectorAll("[data-go]").forEach(button => {
        button.addEventListener("click", () => {
            showPage(button.dataset.go);
        });
    });

    window.showSentinelPage = showPage;


    // ======================================================
    // 3. METRIC CARDS
    // ======================================================

    function renderMetrics(containerId, metrics) {

        const container = $(containerId);

        if (!container) return;

        container.innerHTML = metrics.map(metric => `
            <div class="metric-card">
                <div class="metric-label">${metric.label}</div>
                <div class="metric-value">${metric.value}</div>
                <div class="metric-note">${metric.note}</div>
            </div>
        `).join("");
    }

    renderMetrics("overviewMetrics", [
        {
            label: "Federated accuracy",
            value: "99.8962%",
            note: "Independent test set"
        },
        {
            label: "Federated F1-score",
            value: "99.8921%",
            note: "Benign / DDoS classification"
        },
        {
            label: "Participating clients",
            value: "05",
            note: "Simulated IoT clients"
        },
        {
            label: "Training rounds",
            value: "05",
            note: "FedAvg experiment"
        }
    ]);

    renderMetrics("energyMetrics", [
        {
            label: "Energy reduction",
            value: "32.4%",
            note: "Simulated comparison"
        },
        {
            label: "Standard participation",
            value: "25",
            note: "5 clients × 5 rounds"
        },
        {
            label: "Energy-aware participation",
            value: "15",
            note: "Selected participation events"
        }
    ]);


    // ======================================================
    // 4. CHART UTILITIES
    // ======================================================

    function prepareCanvas(canvasId) {

        const canvas = $(canvasId);

        if (!canvas) return null;

        const rect = canvas.getBoundingClientRect();

        if (rect.width === 0) return null;

        const ratio = window.devicePixelRatio || 1;
        const height = canvas.clientHeight || 250;

        canvas.width = Math.round(rect.width * ratio);
        canvas.height = Math.round(height * ratio);

        const ctx = canvas.getContext("2d");

        if (!ctx) return null;

        ctx.setTransform(ratio, 0, 0, ratio, 0, 0);

        return {
            canvas,
            ctx,
            width: rect.width,
            height
        };
    }

    function chartColors() {

        return {
            teal: "#53e0d1",
            orange: "#ff9867",
            blue: "#7e9dff",
            purple: "#b38cff",
            muted: "#84909e",
            grid: "rgba(145,160,175,0.14)",
            text: "#c4ced9"
        };
    }

    function drawChartBackground(ctx, width, height) {

        const colors = chartColors();

        ctx.clearRect(0, 0, width, height);

        ctx.strokeStyle = colors.grid;
        ctx.lineWidth = 1;

        for (let i = 0; i < 5; i++) {

            const y = 30 + (height - 65) * i / 4;

            ctx.beginPath();
            ctx.moveTo(45, y);
            ctx.lineTo(width - 15, y);
            ctx.stroke();
        }
    }


    // ======================================================
    // 5. BAR CHART
    // ======================================================

    function drawBarChart(canvasId, labels, datasets, options = {}) {

        const chart = prepareCanvas(canvasId);

        if (!chart) return;

        const { ctx, width, height } = chart;
        const colors = chartColors();

        drawChartBackground(ctx, width, height);

        const left = 48;
        const right = 15;
        const top = 25;
        const bottom = 42;

        const chartWidth = width - left - right;
        const chartHeight = height - top - bottom;

        const allValues = datasets.flatMap(dataset => dataset.values);

        const maxValue = options.max ||
            Math.max(...allValues, 1) * 1.15;

        ctx.fillStyle = colors.muted;
        ctx.font = "11px DM Mono, monospace";
        ctx.textAlign = "right";

        for (let i = 0; i <= 4; i++) {

            const value = maxValue * (4 - i) / 4;
            const y = top + chartHeight * i / 4;

            ctx.fillText(
                options.formatY
                    ? options.formatY(value)
                    : value.toFixed(0),
                left - 8,
                y + 4
            );
        }

        const groupWidth = chartWidth / labels.length;

        const barWidth = Math.min(
            28,
            groupWidth / (datasets.length + 1)
        );

        labels.forEach((label, index) => {

            const center = left + groupWidth * index + groupWidth / 2;

            datasets.forEach((dataset, datasetIndex) => {

                const value = dataset.values[index];

                if (value === undefined || value === null) return;

                const barHeight = Math.max(
                    0,
                    (value / maxValue) * chartHeight
                );

                const x = center
                    - (datasets.length * barWidth) / 2
                    + datasetIndex * barWidth;

                const y = top + chartHeight - barHeight;

                ctx.fillStyle = dataset.color;

                ctx.beginPath();

                if (ctx.roundRect) {
                    ctx.roundRect(
                        x,
                        y,
                        Math.max(1, barWidth - 4),
                        barHeight,
                        4
                    );
                } else {
                    ctx.rect(
                        x,
                        y,
                        Math.max(1, barWidth - 4),
                        barHeight
                    );
                }

                ctx.fill();
            });

            ctx.fillStyle = colors.text;
            ctx.textAlign = "center";
            ctx.font = "10px DM Mono, monospace";

            ctx.fillText(label, center, height - 12);
        });

        if (options.legend) {
            drawLegend(ctx, datasets, width);
        }
    }


    // ======================================================
    // 6. LINE CHART
    // ======================================================

    function drawLineChart(canvasId, labels, datasets, options = {}) {

        const chart = prepareCanvas(canvasId);

        if (!chart) return;

        const { ctx, width, height } = chart;
        const colors = chartColors();

        drawChartBackground(ctx, width, height);

        const left = 48;
        const right = 20;
        const top = 25;
        const bottom = 42;

        const chartWidth = width - left - right;
        const chartHeight = height - top - bottom;

        const minValue = options.min ?? 0;
        const maxValue = options.max ?? 100;

        ctx.font = "11px DM Mono, monospace";
        ctx.fillStyle = colors.muted;
        ctx.textAlign = "right";

        for (let i = 0; i <= 4; i++) {

            const value = maxValue -
                (maxValue - minValue) * i / 4;

            const y = top + chartHeight * i / 4;

            ctx.fillText(
                value.toFixed(options.decimals ?? 0),
                left - 8,
                y + 4
            );
        }

        datasets.forEach(dataset => {

            if (!dataset.values.length) return;

            ctx.strokeStyle = dataset.color;
            ctx.lineWidth = 2.5;
            ctx.lineJoin = "round";
            ctx.lineCap = "round";

            ctx.beginPath();

            dataset.values.forEach((value, index) => {

                const x = labels.length <= 1
                    ? left + chartWidth / 2
                    : left + chartWidth * index / (labels.length - 1);

                const y = top + chartHeight
                    - ((value - minValue) / (maxValue - minValue))
                    * chartHeight;

                if (index === 0) {
                    ctx.moveTo(x, y);
                } else {
                    ctx.lineTo(x, y);
                }
            });

            ctx.stroke();

            dataset.values.forEach((value, index) => {

                const x = labels.length <= 1
                    ? left + chartWidth / 2
                    : left + chartWidth * index / (labels.length - 1);

                const y = top + chartHeight
                    - ((value - minValue) / (maxValue - minValue))
                    * chartHeight;

                ctx.fillStyle = dataset.color;

                ctx.beginPath();
                ctx.arc(x, y, 4, 0, Math.PI * 2);
                ctx.fill();
            });
        });

        ctx.fillStyle = colors.text;
        ctx.font = "10px DM Mono, monospace";
        ctx.textAlign = "center";

        labels.forEach((label, index) => {

            const x = labels.length <= 1
                ? left + chartWidth / 2
                : left + chartWidth * index / (labels.length - 1);

            ctx.fillText(label, x, height - 12);
        });

        if (options.legend) {
            drawLegend(ctx, datasets, width);
        }
    }


    // ======================================================
    // 7. DONUT CHART
    // ======================================================

    function drawDonutChart(canvasId, values, labels, colorsList) {

        const chart = prepareCanvas(canvasId);

        if (!chart) return;

        const { ctx, width, height } = chart;

        ctx.clearRect(0, 0, width, height);

        const total = values.reduce((sum, value) => sum + value, 0);

        if (total <= 0) return;

        const cx = width / 2;
        const cy = height / 2;

        const radius = Math.min(width, height) * 0.31;
        const thickness = radius * 0.34;

        let angle = -Math.PI / 2;

        values.forEach((value, index) => {

            const slice = (value / total) * Math.PI * 2;

            ctx.beginPath();

            ctx.arc(
                cx,
                cy,
                radius,
                angle,
                angle + slice
            );

            ctx.strokeStyle = colorsList[index];
            ctx.lineWidth = thickness;
            ctx.lineCap = "butt";
            ctx.stroke();

            angle += slice;
        });

        ctx.textAlign = "center";

        ctx.fillStyle = "#edf2f7";
        ctx.font = "bold 23px Manrope, sans-serif";

        ctx.fillText(numberFormat(total), cx, cy + 2);

        ctx.fillStyle = "#8b98a7";
        ctx.font = "11px DM Mono, monospace";

        ctx.fillText("TRAINING ROWS", cx, cy + 23);
    }


    // ======================================================
    // 8. CHART LEGENDS
    // ======================================================

    function drawLegend(ctx, datasets, width) {

        const totalWidth = datasets.length * 125;
        const startX = Math.max(20, (width - totalWidth) / 2);

        datasets.forEach((dataset, index) => {

            const x = startX + index * 125;
            const y = 12;

            ctx.fillStyle = dataset.color;
            ctx.fillRect(x, y, 9, 9);

            ctx.fillStyle = "#b8c4d0";
            ctx.font = "10px DM Mono, monospace";
            ctx.textAlign = "left";

            ctx.fillText(dataset.label, x + 15, y + 9);
        });
    }


    // ======================================================
    // 9. CHART RENDERING
    // ======================================================

    const COLORS = chartColors();

    function drawAllCharts() {

        drawBarChart(
            "overviewQuality",
            ["RF", "Central NN", "Fed NN"],
            [{
                label: "Accuracy (%)",
                color: COLORS.teal,
                values: [99.9948, 99.9740, 99.8962]
            }],
            { max: 105 }
        );

        drawBarChart(
            "clientStack",
            ["C1", "C2", "C3", "C4", "C5"],
            [
                {
                    label: "Benign",
                    color: COLORS.teal,
                    values: [7992, 7992, 7992, 7992, 7992]
                },
                {
                    label: "DDoS",
                    color: COLORS.orange,
                    values: [7419, 7419, 7419, 7420, 7420]
                }
            ],
            { max: 18000 }
        );

        drawDonutChart(
            "overallDonut",
            [39960, 37097],
            ["Benign", "DDoS"],
            [COLORS.teal, COLORS.orange]
        );

        drawLineChart(
            "roundAccuracy",
            ["1", "2", "3", "4", "5"],
            [{
                label: "Accuracy",
                color: COLORS.teal,
                values: [97.2, 98.6, 99.2, 99.6, 99.8962]
            }],
            { min: 95, max: 100 }
        );

        drawBarChart(
            "participationChart",
            ["R1", "R2", "R3", "R4", "R5"],
            [
                {
                    label: "Standard",
                    color: COLORS.blue,
                    values: [5, 5, 5, 5, 5]
                },
                {
                    label: "Energy-aware",
                    color: COLORS.teal,
                    values: [3, 3, 3, 3, 3]
                }
            ],
            { max: 6 }
        );

        drawBarChart(
            "energyRounds",
            ["R1", "R2", "R3", "R4", "R5"],
            [
                {
                    label: "Standard",
                    color: COLORS.orange,
                    values: [15, 15, 15, 15, 15]
                },
                {
                    label: "Energy-aware",
                    color: COLORS.teal,
                    values: [10.14, 10.14, 10.14, 10.14, 10.14]
                }
            ],
            { max: 18 }
        );

        drawBarChart(
            "energyCompare",
            ["Standard", "Energy-aware"],
            [{
                label: "Energy",
                color: COLORS.teal,
                values: [75, 50.7]
            }],
            { max: 85 }
        );
    }


    // ======================================================
    // 10. CLIENT TABLE
    // ======================================================

    function renderClientTable() {

        const table = $("clientTable");

        if (!table) return;

        const clients = [
            { name: "Client 01", benign: 7992, ddos: 7419 },
            { name: "Client 02", benign: 7992, ddos: 7419 },
            { name: "Client 03", benign: 7992, ddos: 7419 },
            { name: "Client 04", benign: 7992, ddos: 7420 },
            { name: "Client 05", benign: 7992, ddos: 7420 }
        ];

        table.innerHTML = clients.map(client => {

            const total = client.benign + client.ddos;

            const majority = client.benign >= client.ddos
                ? "Benign"
                : "DDoS";

            return `
                <tr>
                    <td>${client.name}</td>
                    <td>${numberFormat(total)}</td>
                    <td>${numberFormat(client.benign)}</td>
                    <td>${numberFormat(client.ddos)}</td>
                    <td>${majority}</td>
                </tr>
            `;
        }).join("");
    }


    // ======================================================
    // 11. FEDERATED ROUND ANIMATION
    // ======================================================

    const runRoundButton = $("runRound");
    const roundOutput = $("roundOutput");

    let roundRunning = false;

    function activateFlowElement(element, duration = 850, color = "#53e0d1") {

        if (!element) return Promise.resolve();

        return new Promise(resolve => {

            const originalStyles = {
                boxShadow: element.style.boxShadow,
                borderColor: element.style.borderColor,
                background: element.style.background,
                color: element.style.color,
                transform: element.style.transform,
                transition: element.style.transition
            };

            element.style.transition = "all 0.3s ease";
            element.style.borderColor = color;
            element.style.boxShadow =
                `0 0 14px ${color}70, 0 0 28px ${color}35`;

            element.style.background = `${color}18`;
            element.style.transform = "translateY(-3px) scale(1.02)";

            setTimeout(() => {

                element.style.boxShadow = originalStyles.boxShadow;
                element.style.borderColor = originalStyles.borderColor;
                element.style.background = originalStyles.background;
                element.style.color = originalStyles.color;
                element.style.transform = originalStyles.transform;
                element.style.transition = originalStyles.transition;

                resolve();

            }, duration);
        });
    }

    if (runRoundButton) {

        runRoundButton.addEventListener("click", async () => {

            if (roundRunning) return;

            roundRunning = true;
            runRoundButton.disabled = true;

            const flow = document.querySelector(".fed-flow");

            const globalModel = flow?.querySelector(
                ".fed-step:not(.agg):not(.return)"
            );

            const connectors = flow?.querySelectorAll(".fed-connector") || [];
            const clients = flow?.querySelectorAll(".fed-client") || [];
            const aggregator = flow?.querySelector(".fed-step.agg");
            const updatedModel = flow?.querySelector(".fed-step.return");

            const clientLabels = Array.from(clients).map(client => {
                const small = client.querySelector("small");
                return small ? small.textContent : "";
            });

            clients.forEach((client, index) => {

                client.classList.remove("active");

                const small = client.querySelector("small");

                if (small && clientLabels[index]) {
                    small.textContent = clientLabels[index];
                }

                client.style.boxShadow = "";
                client.style.borderColor = "";
                client.style.background = "";
                client.style.transform = "";
            });

            const status = (message) => {
                if (roundOutput) roundOutput.textContent = message;
            };

            try {

                status("Step 1/6 — Initial global model ready...");
                await activateFlowElement(globalModel, 850);

                status("Step 2/6 — Broadcasting global model to clients...");
                await activateFlowElement(connectors[0], 900);

                status("Step 3/6 — Clients are training locally...");

                for (let i = 0; i < clients.length; i++) {

                    const client = clients[i];
                    const small = client.querySelector("small");

                    client.classList.add("active");

                    if (small) small.textContent = "Training locally...";

                    await activateFlowElement(client, 750, "#7e9dff");

                    if (small) small.textContent = "Local model ready";

                    await wait(250);

                    client.classList.remove("active");
                }

                clients.forEach((client, index) => {
                    const small = client.querySelector("small");
                    if (small) small.textContent = clientLabels[index];
                });

                status("Step 4/6 — Client updates are returning to the server...");
                await activateFlowElement(connectors[1], 1000);

                status("Step 5/6 — Aggregating client updates using FedAvg...");
                await activateFlowElement(aggregator, 1200, "#b38cff");

                status("Step 6/6 — Updating the global model...");
                await activateFlowElement(connectors[2], 700);
                await activateFlowElement(updatedModel, 1200, "#65d6a4");

                status(
                    "Round animation completed — frontend visualization only; no new training occurred."
                );

            } catch (error) {

                console.error("Federated animation error:", error);
                status("Animation stopped because an error occurred.");

            } finally {

                clients.forEach((client, index) => {

                    client.classList.remove("active");

                    const small = client.querySelector("small");

                    if (small) small.textContent = clientLabels[index];
                });

                runRoundButton.disabled = false;
                roundRunning = false;
            }
        });
    }


    // ======================================================
    // 12. SECURITY CENTER SIMULATION
    // ======================================================

    let securityTotal = 0;
    let securityBenign = 0;
    let securityAttacks = 0;

    function updateSecurityCounters() {

        setText("securityTotal", numberFormat(securityTotal));
        setText("securityBenign", numberFormat(securityBenign));
        setText("securityAttacks", numberFormat(securityAttacks));
    }

    function addSecurityHistory(type, description) {

        const history = $("securityHistory");

        if (!history) return;

        const empty = history.querySelector("p");
        if (empty) history.innerHTML = "";

        const item = document.createElement("div");
        item.className = "security-history-item";

        const time = new Date().toLocaleTimeString();

        item.innerHTML = `
            <div class="history-icon ${type}">
                ${type === "attack" ? "⚠" : "✓"}
            </div>
            <div class="history-content">
                <b>${type === "attack" ? "DDoS scenario" : "Benign scenario"}</b>
                <small>${description}</small>
            </div>
            <time>${time}</time>
        `;

        history.prepend(item);
    }

    function simulateSecurity(type) {

        securityTotal++;

        const isAttack = type === "attack";

        if (isAttack) securityAttacks++;
        else securityBenign++;

        updateSecurityCounters();

        const result = $("securityResult");

        if (result) {

            result.innerHTML = isAttack
                ? `
                    <div class="result-alert attack">
                        <span class="result-symbol">⚠</span>
                        <div>
                            <h3>Attack scenario generated</h3>
                            <p>
                                Simulated DDoS traffic was selected.
                                This is a demonstration scenario, not a
                                live model prediction.
                            </p>
                            <strong>Classification: DDoS / ATTACK</strong>
                        </div>
                    </div>
                `
                : `
                    <div class="result-alert benign">
                        <span class="result-symbol">✓</span>
                        <div>
                            <h3>Benign scenario generated</h3>
                            <p>
                                Normal simulated traffic was selected.
                                No live model inference was performed.
                            </p>
                            <strong>Classification: BENIGN</strong>
                        </div>
                    </div>
                `;
        }

        const status = $("securityStatus");

        if (status) {

            status.textContent = isAttack
                ? "ATTACK SCENARIO"
                : "BENIGN SCENARIO";

            status.className = isAttack
                ? "status-pill warn"
                : "status-pill good";
        }

        addSecurityHistory(
            type,
            isAttack
                ? "Simulated attack event generated by the user."
                : "Simulated normal traffic generated by the user."
        );
    }

    if ($("simulateBenign")) {
        $("simulateBenign").addEventListener("click", () => {
            simulateSecurity("benign");
        });
    }

    if ($("simulateDDoS")) {
        $("simulateDDoS").addEventListener("click", () => {
            simulateSecurity("attack");
        });
    }

    if ($("resetSecurity")) {

        $("resetSecurity").addEventListener("click", () => {

            securityTotal = 0;
            securityBenign = 0;
            securityAttacks = 0;

            updateSecurityCounters();

            const result = $("securityResult");

            if (result) {
                result.innerHTML =
                    "<p>Security counters reset. Select a scenario to begin.</p>";
            }

            const status = $("securityStatus");

            if (status) {
                status.textContent = "READY";
                status.className = "status-pill good";
            }

            const history = $("securityHistory");

            if (history) {
                history.innerHTML = "<p>No security events yet.</p>";
            }
        });
    }


    // ======================================================
    // 13. SECURITY HISTORY CLEAR
    // ======================================================

    if ($("clearSecurityHistory")) {

        $("clearSecurityHistory").addEventListener("click", () => {

            const history = $("securityHistory");

            if (history) {
                history.innerHTML = "<p>No security events yet.</p>";
            }
        });
    }


    // ======================================================
    // 14. SECURITY PIPELINE
    // ======================================================

    const securitySteps = {

        input: {
            title: "Traffic input",
            description:
                "Simulated network traffic enters the pipeline. A real IDS would capture packet or flow information from a network interface."
        },

        processing: {
            title: "Feature processing",
            description:
                "Network information is transformed into numeric features such as flow rate, protocol, packet statistics and flags."
        },

        model: {
            title: "ML detection",
            description:
                "A trained intrusion-detection model classifies feature vectors as benign or attack. Scenario buttons do not execute live inference."
        },

        response: {
            title: "Response",
            description:
                "A real system could log an alert, notify an administrator or initiate a policy-based response. This dashboard demonstrates the response stage."
        }
    };

    document.querySelectorAll("[data-security-step]").forEach(button => {

        button.addEventListener("click", () => {

            const step = securitySteps[button.dataset.securityStep];

            if (!step) return;

            document.querySelectorAll("[data-security-step]").forEach(btn => {
                btn.classList.remove("active");
            });

            button.classList.add("active");

            const info = $("securityStepInfo");

            if (info) {
                info.innerHTML = `
                    <h4>${step.title}</h4>
                    <p>${step.description}</p>
                `;
            }
        });
    });


    // ======================================================
    // 15. INTERACTIVE IOT TRAFFIC ENVIRONMENT
    // ======================================================

    const packet = $("trafficPacket");

    let packetX = 185;
    let trafficRunning = false;
    let trafficTimer = null;

    let packetsProcessed = 0;
    let benignPackets = 0;
    let attackPackets = 0;

    let activeNodeIndex = 0;
    let selectedFlowNode = "sensors";

    const flowNodeOrder = [
        "sensors",
        "gateway",
        "features",
        "ml",
        "output"
    ];

    const flowDescriptions = {

        sensors: {
            title: "IoT Sensor Network",
            description:
                "Connected IoT devices generate network traffic and environmental telemetry. All devices shown here are simulated."
        },

        gateway: {
            title: "Network Gateway",
            description:
                "The gateway collects traffic from IoT devices and forwards it to the network processing layer."
        },

        features: {
            title: "Feature Processing",
            description:
                "Network traffic is represented using numeric flow features. The trained model uses preprocessed dataset features."
        },

        ml: {
            title: "SentinelFL Detection Layer",
            description:
                "The intrusion detection model classifies network traffic. This traffic animation does not invoke the actual Random Forest model."
        },

        output: {
            title: "Detection Output",
            description:
                "Traffic is assigned a simulated BENIGN or ATTACK label. The label generated here is not an actual model prediction."
        }
    };

    function showTrafficNodeInfo(key, extraMessage = "") {

        const data = flowDescriptions[key];
        const info = $("trafficNodeInfo");

        if (!data || !info) return;

        info.innerHTML = `
            <h4>${data.title}</h4>
            <p>${data.description}</p>
            ${extraMessage ? `<p class="traffic-event-info">${extraMessage}</p>` : ""}
        `;
    }

    // Network nodes are clickable.
    document.querySelectorAll("[data-flow-node]").forEach(node => {

        node.style.cursor = "pointer";

        node.addEventListener("click", () => {

            document.querySelectorAll("[data-flow-node]").forEach(n => {
                n.classList.remove("selected");
            });

            node.classList.add("selected");

            selectedFlowNode = node.dataset.flowNode;

            showTrafficNodeInfo(selectedFlowNode);
        });
    });

    function updateTrafficCounters() {

        setText("packetsProcessed", numberFormat(packetsProcessed));
        setText("benignPackets", numberFormat(benignPackets));
        setText("attackPackets", numberFormat(attackPackets));
    }

    function generatePacket() {

        packetsProcessed++;

        // Random illustrative classification.
        const isAttack = Math.random() < 0.25;

        if (isAttack) attackPackets++;
        else benignPackets++;

        if (packet) {

            packet.setAttribute("cx", packetX);

            packet.setAttribute(
                "class",
                isAttack
                    ? "traffic-packet attack"
                    : "traffic-packet benign"
            );
        }

        updateTrafficCounters();

        activeNodeIndex =
            (activeNodeIndex + 1) % flowNodeOrder.length;

        const currentNode = flowNodeOrder[activeNodeIndex];

        showTrafficNodeInfo(
            selectedFlowNode,
            `Latest simulated packet: ${isAttack ? "ATTACK" : "BENIGN"} | ` +
            `Total packets: ${packetsProcessed} | ` +
            `Active network stage: ${flowDescriptions[currentNode].title}`
        );

        if (isAttack) {
            setTrafficStatus(
                "⚠ ATTACK TRAFFIC SIMULATED",
                "status-pill warn"
            );
        } else if (trafficRunning) {
            setTrafficStatus(
                "TRAFFIC RUNNING",
                "status-pill good"
            );
        }
    }

    function trafficTick() {

        packetX += 16;

        if (packetX > 975) {
            packetX = 185;
        }

        generatePacket();

        if (packet) {
            packet.setAttribute("cx", packetX);
        }
    }

    const startTrafficButton = $("startTraffic");
    const stopTrafficButton = $("stopTraffic");
    const clearTrafficButton = $("clearTraffic");

    function setTrafficStatus(text, className = "status-pill good") {

        const status = $("iotFlowStatus");

        if (!status) return;

        status.textContent = text;
        status.className = className;
    }

    // START
    if (startTrafficButton) {

        startTrafficButton.addEventListener("click", () => {

            if (trafficRunning) return;

            trafficRunning = true;

            setTrafficStatus("TRAFFIC RUNNING", "status-pill good");

            trafficTick();

            trafficTimer = setInterval(trafficTick, 350);
        });
    }

    // STOP
    if (stopTrafficButton) {

        stopTrafficButton.addEventListener("click", () => {

            trafficRunning = false;

            clearInterval(trafficTimer);
            trafficTimer = null;

            setTrafficStatus("TRAFFIC PAUSED", "status-pill warn");
        });
    }

    // CLEAR
    if (clearTrafficButton) {

        clearTrafficButton.addEventListener("click", () => {

            trafficRunning = false;

            clearInterval(trafficTimer);
            trafficTimer = null;

            packetsProcessed = 0;
            benignPackets = 0;
            attackPackets = 0;

            packetX = 185;
            activeNodeIndex = 0;

            if (packet) {
                packet.setAttribute("cx", packetX);
                packet.setAttribute("class", "traffic-packet benign");
            }

            updateTrafficCounters();

            setTrafficStatus("SIMULATION READY", "status-pill good");

            showTrafficNodeInfo(selectedFlowNode);
        });
    }


    // ======================================================
    // 16. SENSOR VALUE SIMULATION
    // ======================================================

    let sensorTimer = null;

    function updateSensors() {

        const abnormalTemperature = Math.random() < 0.08;
        const abnormalSmoke = Math.random() < 0.08;

        const temperature = abnormalTemperature
            ? (33 + Math.random() * 9).toFixed(1)
            : (24 + Math.random() * 6).toFixed(1);

        const smoke = abnormalSmoke
            ? Math.floor(40 + Math.random() * 80)
            : Math.floor(5 + Math.random() * 25);

        const light = Math.floor(200 + Math.random() * 600);

        const motion = Math.random() > 0.55
            ? "Active"
            : "Inactive";

        setText("temperatureValue", temperature + " °C");
        setText("smokeValue", smoke + " ppm");
        setText("lightValue", light + " lux");
        setText("motionValue", motion);

        const temperatureAlert = Number(temperature) >= 33;
        const smokeAlert = smoke >= 40;

        const sensorStatusElement = $("sensorStatus");

        if (temperatureAlert || smokeAlert) {

            if (sensorStatusElement) {
                sensorStatusElement.textContent = "⚠ ABNORMAL READING";
                sensorStatusElement.className = "status-pill warn";
            }

            const sensorDetailElement = $("sensorDetail");

            if (sensorDetailElement) {
                sensorDetailElement.innerHTML = `
                    <h4>⚠ Environmental Alert</h4>
                    <p>
                        ${temperatureAlert
                            ? "Temperature is above the simulated threshold. "
                            : ""}
                        ${smokeAlert
                            ? "Smoke reading has exceeded the simulated threshold."
                            : ""}
                    </p>
                    <p>
                        Temperature: ${temperature} °C |
                        Smoke: ${smoke} ppm
                    </p>
                    <small>
                        Simulated sensor readings only. No physical sensor is connected.
                    </small>
                `;
            }

        } else {

            if (sensorStatusElement) {
                sensorStatusElement.textContent = "SENSORS NORMAL";
                sensorStatusElement.className = "status-pill good";
            }
        }
    }

    function startSensorUpdates() {

        if (sensorTimer) return;

        updateSensors();

        sensorTimer = setInterval(updateSensors, 2500);
    }

    function stopSensorUpdates() {

        clearInterval(sensorTimer);
        sensorTimer = null;

        setText("sensorStatus", "SIMULATION PAUSED");
    }


    // ======================================================
    // 17. SENSOR DETAILS
    // ======================================================

    const sensorDescriptions = {

        temperature: {
            title: "Temperature Sensor",
            description:
                "Monitors ambient temperature. Values are simulated and may occasionally produce an abnormal temperature alert."
        },

        smoke: {
            title: "Smoke Sensor",
            description:
                "Represents a smoke monitoring device. Readings are simulated and may occasionally trigger an environmental warning."
        },

        motion: {
            title: "Motion Sensor",
            description:
                "Detects simulated motion activity. Active and inactive states change randomly."
        },

        light: {
            title: "Light Sensor",
            description:
                "Measures simulated ambient illumination in lux. No physical sensor is connected."
        }
    };

    document.querySelectorAll("[data-sensor]").forEach(sensor => {

        sensor.style.cursor = "pointer";

        sensor.addEventListener("click", () => {

            const key = sensor.dataset.sensor;
            const data = sensorDescriptions[key];

            if (!data) return;

            document.querySelectorAll("[data-sensor]").forEach(item => {
                item.classList.remove("selected");
            });

            sensor.classList.add("selected");

            const detail = $("sensorDetail");

            if (detail) {
                detail.innerHTML = `
                    <h4>${data.title}</h4>
                    <p>${data.description}</p>
                    <small>Select another sensor to inspect its function.</small>
                `;
            }
        });
    });


    // ======================================================
    // 18. INITIALIZATION
    // ======================================================

    renderClientTable();
    updateSecurityCounters();
    updateTrafficCounters();
    drawAllCharts();

    const initiallyActivePage = document.querySelector(".page.active");

    if (initiallyActivePage && initiallyActivePage.id === "page-iot") {
        startSensorUpdates();
    }

    let resizeTimer = null;

    window.addEventListener("resize", () => {

        clearTimeout(resizeTimer);

        resizeTimer = setTimeout(() => {
            drawAllCharts();
        }, 150);
    });

    console.log("SentinelFL dashboard JavaScript loaded successfully.");


    // ======================================================
    // 19. REAL ML DETECTION - RANDOM FOREST API
    // ======================================================

    const runMLDetection = $("runMLDetection");
    const mlPredictionResult = $("mlPredictionResult");
    const mlModelStatus = $("mlModelStatus");

    if (runMLDetection) {

        runMLDetection.addEventListener("click", async () => {

            runMLDetection.disabled = true;
            runMLDetection.textContent = "Analyzing Traffic...";

            if (mlModelStatus) {
                mlModelStatus.textContent = "PROCESSING";
            }

            if (mlPredictionResult) {
                mlPredictionResult.textContent =
                    "Sending traffic sample to the ML model...";
            }

            try {

                const response = await fetch("/api/iot/predict");
                const data = await response.json();

                if (!response.ok || data.status !== "success") {
                    throw new Error(data.message || "Prediction failed.");
                }

                const detection = data.detection || "UNKNOWN";
                const label = data.label || "UNKNOWN";
                const confidence = Number(data.confidence || 0);
                const inferenceTime = Number(data.inference_ms || 0);
                const features = data.features || 0;

                if (mlModelStatus) {
                    mlModelStatus.textContent = "MODEL ONLINE";
                }

                if (mlPredictionResult) {

                    mlPredictionResult.innerHTML = "";

                    const heading = document.createElement("h3");
                    heading.textContent = "ML Prediction Result";

                    const detectionBox = document.createElement("div");
                    detectionBox.className = "ml-result-status";
                    detectionBox.textContent = detection;

                    if (detection.toUpperCase().includes("ATTACK")) {
                        detectionBox.classList.add("danger");
                    } else {
                        detectionBox.classList.add("safe");
                    }

                    const details = document.createElement("div");
                    details.className = "ml-result-details";

                    const resultItems = [
                        ["Classification", label],
                        ["Detection", detection],
                        ["Confidence", confidence.toFixed(2) + "%"],
                        ["Inference Time", inferenceTime.toFixed(2) + " ms"],
                        ["Features Used", features],
                        ["Traffic Source", data.source || "Dataset replay"]
                    ];

                    resultItems.forEach(([name, value]) => {

                        const item = document.createElement("div");
                        item.className = "ml-result-item";

                        const labelElement = document.createElement("span");
                        labelElement.textContent = name;

                        const valueElement = document.createElement("strong");
                        valueElement.textContent = value;

                        item.appendChild(labelElement);
                        item.appendChild(valueElement);
                        details.appendChild(item);
                    });

                    const disclaimer = document.createElement("p");
                    disclaimer.className = "ml-disclaimer";
                    disclaimer.textContent =
                        "Prediction generated by the trained model using a dataset sample. This is not live network traffic.";

                    mlPredictionResult.appendChild(heading);
                    mlPredictionResult.appendChild(detectionBox);
                    mlPredictionResult.appendChild(details);
                    mlPredictionResult.appendChild(disclaimer);
                }

                // Reload database history after successful inference.
                if (typeof loadMLHistory === "function") {
                    await loadMLHistory();
                }

            } catch (error) {

                if (mlPredictionResult) {
                    mlPredictionResult.textContent =
                        "ML detection failed: " + error.message;
                }

                if (mlModelStatus) {
                    mlModelStatus.textContent = "ERROR";
                }

                console.error("ML Detection Error:", error);

            } finally {

                runMLDetection.disabled = false;
                runMLDetection.textContent = "Run ML Detection";
            }
        });
    }


    // ======================================================
    // 20. REAL ML DETECTION HISTORY - SQLITE
    // ======================================================

    async function loadMLHistory() {

        const historyContainer = $("mlDetectionHistory");

        const totalElement = $("realDetectionTotal");
        const benignElement = $("realDetectionBenign");
        const attackElement = $("realDetectionAttacks");

        if (!historyContainer) return;

        historyContainer.innerHTML = "<p>Loading detection history...</p>";

        try {

            const statsResponse = await fetch("/api/iot/statistics");
            const statsData = await statsResponse.json();

            if (!statsResponse.ok) {
                throw new Error("Unable to fetch database statistics");
            }

            const stats = statsData.statistics || statsData;

            if (totalElement) totalElement.textContent = stats.total ?? 0;
            if (benignElement) benignElement.textContent = stats.benign ?? 0;
            if (attackElement) attackElement.textContent = stats.attacks ?? 0;

            const historyResponse = await fetch("/api/iot/history");
            const historyData = await historyResponse.json();

            if (!historyResponse.ok) {
                throw new Error("Unable to fetch detection history");
            }

            const records =
                Array.isArray(historyData) ? historyData :
                historyData.history || historyData.records || historyData.data || [];

            if (!records.length) {

                historyContainer.innerHTML = `
                    <div class="empty-history">
                        <p>No ML detection records found.</p>
                    </div>
                `;

                return;
            }

            historyContainer.innerHTML = "";

            records.forEach(record => {

                const card = document.createElement("div");
                card.className = "security-history-item";

                const detection =
                    record.detection ||
                    record.label ||
                    record.prediction ||
                    "UNKNOWN";

                const isAttack =
                    String(detection).toUpperCase().includes("ATTACK") ||
                    String(detection).toUpperCase().includes("DDOS");

                const rawTimestamp =
                    record.timestamp ||
                    record.created_at ||
                    record.time ||
                    null;

                let timestamp = "Unknown time";

                if (rawTimestamp) {

                    const date = new Date(rawTimestamp);

                    if (!isNaN(date.getTime())) {
                        timestamp = date.toLocaleString("en-IN", {
                            day: "2-digit",
                            month: "short",
                            year: "numeric",
                            hour: "2-digit",
                            minute: "2-digit",
                            hour12: true
                        });
                    }
                }

                const confidence = record.confidence ?? "N/A";

                const inference =
                    record.inference_ms ??
                    record.inference_time ??
                    record.inference ??
                    "N/A";

                card.innerHTML = `
                    <div class="history-record-header">
                        <strong class="${isAttack ? "attack-value" : "benign-value"}">
                            ${isAttack ? "⚠ ATTACK DETECTED" : "✓ BENIGN"}
                        </strong>
                        <span>${timestamp}</span>
                    </div>

                    <div class="history-record-details">
                        <span>Classification: ${detection}</span>
                        <span>Confidence: ${confidence}${confidence !== "N/A" ? "%" : ""}</span>
                        <span>Inference: ${inference}${inference !== "N/A" ? " ms" : ""}</span>
                    </div>
                `;

                historyContainer.appendChild(card);
            });

        } catch (error) {

            console.error("ML history error:", error);

            historyContainer.innerHTML = `
                <div class="empty-history">
                    <p>Unable to load database history.</p>
                    <small>${error.message}</small>
                </div>
            `;
        }
    }


    // ======================================================
    // 21. HISTORY REFRESH BUTTON
    // ======================================================

    const refreshMLHistory = $("refreshMLHistory");

    if (refreshMLHistory) {
        refreshMLHistory.addEventListener("click", loadMLHistory);
    }

    loadMLHistory();

});
// ==========================================================
// NETWORK TRAFFIC -> IDS PIPELINE INTERACTION
// ==========================================================

document.addEventListener("DOMContentLoaded", () => {

    const pipelineNodes = document.querySelectorAll("[data-ids-step]");
    const infoBox = document.getElementById("idsPipelineInfo");

    if (!pipelineNodes.length || !infoBox) {
        console.warn("IDS Pipeline elements not found.");
        return;
    }

    const pipelineInfo = {
        traffic: {
            title: "Network Traffic",
            text: "IoT devices continuously generate network traffic containing packet and connection information."
        },

        features: {
            title: "Feature Extraction",
            text: "Network traffic is converted into numerical features such as packet size, flow duration, protocol, packet rate and connection statistics."
        },

        model: {
            title: "SentinelFL IDS",
            text: "The trained machine learning model analyzes the extracted traffic features and identifies suspicious network patterns."
        },

        classification: {
            title: "Traffic Classification",
            text: "The model classifies traffic as Benign or Attack based on the patterns learned during training."
        }
    };

    pipelineNodes.forEach(node => {

        node.addEventListener("click", () => {

            const step = node.dataset.idsStep;
            const details = pipelineInfo[step];

            if (!details) return;

            pipelineNodes.forEach(n => n.classList.remove("selected"));

            node.classList.add("selected");

            infoBox.innerHTML = `
                <h4>${details.title}</h4>
                <p>${details.text}</p>
            `;

        });

    });

});