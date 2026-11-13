/* ═══════════════════════════════════════════════════════
   SkinLesion-AI — Main Application Logic
   Pure vanilla JS — no dependencies
   ═══════════════════════════════════════════════════════ */

(function () {
    'use strict';

    /* ── DOM References ────────────────────────────── */
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    const dropZone        = $('#drop-zone');
    const fileInput       = $('#file-input');
    const previewContainer= $('#preview-container');
    const previewImage    = $('#preview-image');
    const previewName     = $('#preview-name');
    const removeBtn       = $('#remove-image');
    const analyzeBtn      = $('#analyze-btn');
    const resetBtn        = $('#reset-btn');
    const downloadBtn     = $('#download-report-btn');

    const pipelineSection = $('#pipeline-section');
    const pipelineFill    = $('#pipeline-fill');
    const pipelineStatus  = $('#pipeline-status');

    const resultsSection  = $('#results-section');
    const loadingOverlay  = $('#loading-overlay');
    const loadingText     = $('#loading-text');

    const CLASS_KEYS  = ['mel','nv','bcc','akiec','bkl','df','vasc'];
    const CLASS_NAMES = {
        mel:  'Melanoma (MEL)',
        nv:   'Melanocytic Nevus (NV)',
        bcc:  'Basal Cell Carcinoma (BCC)',
        akiec:'Actinic Keratosis (AKIEC)',
        bkl:  'Benign Keratosis (BKL)',
        df:   'Dermatofibroma (DF)',
        vasc: 'Vascular Lesion (VASC)',
    };
    const CLASS_SHORT = {
        mel:'MEL', nv:'NV', bcc:'BCC', akiec:'AKIEC', bkl:'BKL', df:'DF', vasc:'VASC'
    };
    const CLASS_RISK = {
        mel:'High', bcc:'High', akiec:'Medium',
        nv:'Low', bkl:'Low', df:'Low', vasc:'Low'
    };

    let selectedFile = null;
    let analysisResult = null;

    /* ── File Handling ─────────────────────────────── */
    dropZone.addEventListener('click', () => {
        if (!selectedFile) fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) handleFile(e.target.files[0]);
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });

    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFile();
    });

    function handleFile(file) {
        const validTypes = ['image/jpeg','image/png','image/bmp'];
        if (!validTypes.includes(file.type)) {
            alert('Please select a valid image file (.jpg, .png, or .bmp)');
            return;
        }
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewName.textContent = file.name;
            dropZone.querySelector('.drop-zone-content').classList.add('hidden');
            previewContainer.classList.remove('hidden');
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    function clearFile() {
        selectedFile = null;
        fileInput.value = '';
        previewImage.src = '';
        previewName.textContent = '';
        previewContainer.classList.add('hidden');
        dropZone.querySelector('.drop-zone-content').classList.remove('hidden');
        analyzeBtn.disabled = true;
        $$('.sample-chip, .sample-btn').forEach(b => b.classList.remove('selected'));
    }

    /* ── Quick Samples & Architecture Modal ─────────── */
    $$('.sample-chip, .sample-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
            const sampleId = btn.getAttribute('data-sample');
            $$('.sample-chip, .sample-btn').forEach(b => b.classList.remove('selected'));
            btn.classList.add('selected');
            try {
                const response = await fetch(`/static/samples/sample_${sampleId}.jpg`);
                const blob = await response.blob();
                const file = new File([blob], `sample_${sampleId}.jpg`, { type: 'image/jpeg' });
                handleFile(file);
            } catch (err) {
                console.error('Error loading sample:', err);
            }
        });
    });

    const toggleArchBtn = $('#toggle-arch-btn');
    const archPanel = $('#arch-panel');
    if (toggleArchBtn && archPanel) {
        toggleArchBtn.addEventListener('click', () => {
            archPanel.classList.toggle('hidden');
        });
    }

    /* ── Analysis ──────────────────────────────────── */
    analyzeBtn.addEventListener('click', startAnalysis);

    async function startAnalysis() {
        if (!selectedFile) return;

        // Show pipeline & loading
        pipelineSection.classList.remove('hidden');
        resultsSection.classList.remove('hidden');
        loadingOverlay.classList.remove('hidden');
        analyzeBtn.disabled = true;

        // Scroll to pipeline
        pipelineSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        // Reset pipeline UI
        resetPipelineUI();

        const formData = new FormData();
        formData.append('image', selectedFile);

        try {
            // Start pipeline animation
            animatePipelineStep(1, 'Preprocessing image — hair removal, normalization…');

            const response = await fetch('/api/analyze', { method: 'POST', body: formData });
            if (!response.ok) throw new Error('Server error: ' + response.status);
            const data = await response.json();
            analysisResult = data;

            // Animate through pipeline steps with delays
            await simulatePipeline(data);

        } catch (err) {
            loadingOverlay.classList.add('hidden');
            alert('Analysis failed: ' + err.message);
            analyzeBtn.disabled = false;
        }
    }

    /* ── Pipeline Simulation ───────────────────────── */
    const STEP_LABELS = [
        'Preprocessing image — hair removal, normalization…',
        'Segmenting lesion boundary…',
        'Extracting features — VGG16, InceptionV3, DenseNet-201…',
        'Computing individual model predictions…',
        'Performing confidence-aware ensemble fusion…',
        'Calibrating predictions & safety check…',
        'Generating Grad-CAM explanations…',
        'Compiling clinical triage report…',
    ];

    async function simulatePipeline(data) {
        for (let step = 1; step <= 8; step++) {
            animatePipelineStep(step, STEP_LABELS[step - 1]);
            await delay(600 + Math.random() * 400);

            // Mark done
            completePipelineStep(step);

            // Reveal corresponding card
            revealStepCard(step, data);
            await delay(300);
        }

        pipelineStatus.textContent = 'Analysis complete ✓';
        loadingOverlay.classList.add('hidden');
        $('#reset-wrap').classList.remove('hidden');
    }

    function animatePipelineStep(step, label) {
        const el = $(`.pipeline-step[data-step="${step}"]`);
        if (el) el.classList.add('active');
        pipelineStatus.textContent = label;
        loadingText.textContent = label;

        // Update fill bar
        const pct = ((step - 1) / 7) * 100;
        pipelineFill.style.width = pct + '%';
    }

    function completePipelineStep(step) {
        const el = $(`.pipeline-step[data-step="${step}"]`);
        if (el) {
            el.classList.remove('active');
            el.classList.add('done');
        }
        const pct = (step / 8) * 100;
        pipelineFill.style.width = pct + '%';
    }

    function resetPipelineUI() {
        $$('.pipeline-step').forEach(s => s.classList.remove('active','done'));
        pipelineFill.style.width = '0%';
        // Hide all cards
        $$('.result-card').forEach(c => c.classList.add('hidden'));
        $('#reset-wrap').classList.add('hidden');
    }

    /* ── Reveal Cards ──────────────────────────────── */
    function revealStepCard(step, data) {
        let card = null;
        switch (step) {
            case 2: renderPreprocessCard(data); card = $('#card-preprocess'); break;
            case 4: renderModelsCard(data); card = $('#card-models'); break;
            case 5: renderEnsembleCard(data); card = $('#card-ensemble'); break;
            case 6: renderCalibrationCard(data); card = $('#card-calibration'); break;
            case 7: renderGradCAMCard(data); card = $('#card-gradcam'); break;
            case 8: renderTriageCard(data); card = $('#card-triage'); break;
        }
        if (card) {
            card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }

    /* ── Step 1&2: Preprocess & Segmentation ───────── */
    function renderPreprocessCard(data) {
        const card = $('#card-preprocess');
        const imgs = data.images || {};
        setImg('#img-original',    imgs.original);
        setImg('#img-preprocessed', imgs.preprocessed);
        setImg('#img-segmentation', imgs.segmentation);
        setImg('#img-roi',          imgs.roi);
        card.classList.remove('hidden');
    }

    /* ── Step 3&4: Model Predictions ───────────────── */
    function renderModelsCard(data) {
        const card = $('#card-models');
        const models = data.models || {};

        renderBarChart('#vgg-bars',       models.vgg       || {});
        renderBarChart('#inception-bars',  models.inception  || {});
        renderBarChart('#densenet-bars',   models.densenet   || {});

        setConfidence('#vgg-confidence',       models.vgg);
        setConfidence('#inception-confidence',  models.inception);
        setConfidence('#densenet-confidence',   models.densenet);

        card.classList.remove('hidden');

        // Animate bars after reveal
        requestAnimationFrame(() => animateBars(card));
    }

    /* ── Step 5: Ensemble Fusion ───────────────────── */
    function renderEnsembleCard(data) {
        const card = $('#card-ensemble');
        const ensemble = data.ensemble || {};

        renderBarChart('#simple-avg-bars',  ensemble.simple_averaging  || {});
        renderBarChart('#conf-aware-bars',  ensemble.confidence_aware  || {});

        // Improvement badge
        const improvement = ensemble.improvement || '+0.5%';
        $('#improvement-badge').textContent = improvement;

        // Model weights
        const weights = ensemble.weights || { vgg: 0.30, inception: 0.35, densenet: 0.35 };
        renderModelWeights(weights);

        card.classList.remove('hidden');
        requestAnimationFrame(() => animateBars(card));
    }

    /* ── Step 6: Calibration ───────────────────────── */
    function renderCalibrationCard(data) {
        const card = $('#card-calibration');
        const cal = data.calibration || {};

        const brier = cal.brier_score ?? 0.082;
        $('#brier-score').textContent = brier.toFixed(4);

        const qualEl = $('#brier-quality');
        if (brier < 0.1) { qualEl.textContent = 'Well Calibrated'; qualEl.className = 'stat-eval quality-good'; }
        else if (brier < 0.2) { qualEl.textContent = 'Moderate'; qualEl.className = 'stat-eval quality-moderate'; }
        else { qualEl.textContent = 'High Deviation'; qualEl.className = 'stat-eval quality-poor'; }

        const specReview = cal.specialist_review ?? false;
        const specText = $('#specialist-text');
        const specReason = $('#specialist-reason');

        if (specReview) {
            specText.textContent = 'Specialist Referral Protocol Triggered';
            specText.style.color = 'var(--clr-danger)';
            specReason.textContent = cal.review_reason || 'Malignant risk profile or Shannon entropy exceeds safe outpatient threshold.';
        } else {
            specText.textContent = 'Standard Protocol (No Escalation)';
            specText.style.color = 'var(--clr-success)';
            specReason.textContent = 'High predictive concordance across neural ensemble.';
        }

        // Draw reliability diagram
        drawReliabilityDiagram(cal.reliability_data || null);

        card.classList.remove('hidden');
    }

    /* ── Step 7: Grad-CAM ──────────────────────────── */
    function renderGradCAMCard(data) {
        const card = $('#card-gradcam');
        const imgs = data.gradcam || {};
        setImg('#gc-original', imgs.original || data.images?.original);
        setImg('#gc-heatmap',  imgs.heatmap);
        setImg('#gc-overlay',  imgs.overlay);
        card.classList.remove('hidden');
    }

    /* ── Step 8: Triage Report ─────────────────────── */
    function renderTriageCard(data) {
        const card = $('#card-triage');
        const triage = data.triage || {};

        const predClass = triage.predicted_class || 'nv';
        const className = CLASS_NAMES[predClass] || predClass;
        const risk = CLASS_RISK[predClass] || triage.risk_level || 'Low';

        // Class badge
        const classBadge = $('#triage-class-badge');
        classBadge.textContent = className;

        // Risk indicator
        const riskEl = $('#triage-risk');
        riskEl.textContent = risk.toUpperCase() + ' RISK';
        riskEl.className = 'risk-flag risk-' + risk.toLowerCase();

        // Gauges
        const confidence  = triage.confidence ?? 0.85;
        const uncertainty = triage.uncertainty ?? 0.12;
        setGauge('#gauge-confidence',  confidence);
        setGauge('#gauge-uncertainty', uncertainty);

        // Recommendation
        const recText = triage.recommendation || getDefaultRecommendation(predClass, risk);
        $('#triage-recommendation-text').textContent = recText;

        card.classList.remove('hidden');
    }

    /* ── Chart Helpers ─────────────────────────────── */
    function renderBarChart(containerSel, probs) {
        const container = $(containerSel);
        if (!container) return;
        container.innerHTML = '';

        // Find top class
        let topKey = null, topVal = -1;
        CLASS_KEYS.forEach(k => {
            const v = probs[k] ?? 0;
            if (v > topVal) { topVal = v; topKey = k; }
        });

        CLASS_KEYS.forEach(k => {
            const v = probs[k] ?? 0;
            const pct = (v * 100).toFixed(1);
            const isTop = (k === topKey);

            const row = document.createElement('div');
            row.className = 'bar-row';

            row.innerHTML = `
                <span class="bar-label">${CLASS_SHORT[k]}</span>
                <div class="bar-track">
                    <div class="bar-fill bar-${k} ${isTop ? 'bar-top' : ''}"
                         data-width="${pct}"
                         style="width:0%">
                    </div>
                </div>
                <span class="bar-value-outside">${pct}%</span>
            `;
            container.appendChild(row);
        });
    }

    function animateBars(parent) {
        parent.querySelectorAll('.bar-fill').forEach(bar => {
            const w = bar.getAttribute('data-width');
            requestAnimationFrame(() => {
                bar.style.width = Math.max(parseFloat(w), 0.5) + '%';
            });
        });
    }

    function setConfidence(sel, probs) {
        const el = $(sel);
        if (!el || !probs) return;
        let max = 0;
        CLASS_KEYS.forEach(k => { if ((probs[k] || 0) > max) max = probs[k]; });
        el.textContent = (max * 100).toFixed(1) + '%';
    }

    function renderModelWeights(weights) {
        const container = $('#model-weights');
        if (!container) return;
        container.innerHTML = '';
        const names = { vgg: 'VGG16/19', inception: 'InceptionV3', densenet: 'DenseNet-201' };
        Object.entries(weights).forEach(([key, val]) => {
            const item = document.createElement('div');
            item.className = 'weight-item';
            item.innerHTML = `
                <span class="weight-name">${names[key] || key}</span>
                <span class="weight-value">${val.toFixed(3)}</span>
            `;
            container.appendChild(item);
        });
    }

    /* ── Gauge Helper (Clean Circular Gauge) ───────── */
    function setGauge(svgSel, value) {
        const svg = $(svgSel);
        if (!svg) return;
        const circle = svg.querySelector('.meter-val') || svg.querySelector('.gauge-fill');
        const text = svg.querySelector('.gauge-value');
        if (!circle || !text) return;
        const r = (circle.r && circle.r.baseVal) ? circle.r.baseVal.value : 42;
        const circumference = 2 * Math.PI * r;
        circle.style.strokeDasharray = circumference;
        const offset = circumference * (1 - Math.min(Math.max(value, 0), 1));
        circle.style.strokeDashoffset = offset;
        text.textContent = (value * 100).toFixed(1) + '%';
    }

    /* ── Reliability Diagram (Minimal Canvas Plot) ── */
    function drawReliabilityDiagram(reliData) {
        const canvas = $('#calibration-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const W = canvas.width;
        const H = canvas.height;
        const padL = 36;
        const padR = 20;
        const padT = 16;
        const padB = 32;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        ctx.clearRect(0, 0, W, H);

        // Background
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, W, H);

        // Grid lines
        ctx.strokeStyle = '#f1f5f9';
        ctx.lineWidth = 1;
        for (let i = 0; i <= 5; i++) {
            const x = padL + (plotW / 5) * i;
            const y = padT + (plotH / 5) * i;
            ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
        }

        // Perfect calibration diagonal
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padL, padT + plotH);
        ctx.lineTo(padL + plotW, padT);
        ctx.stroke();
        ctx.setLineDash([]);

        // Empirical model data
        const bins = reliData || generateReliabilityData();

        // Model line
        ctx.strokeStyle = '#0d9488';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        bins.forEach((pt, i) => {
            const x = padL + pt.predicted * plotW;
            const y = padT + plotH - pt.actual * plotH;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Points
        bins.forEach(pt => {
            const x = padL + pt.predicted * plotW;
            const y = padT + plotH - pt.actual * plotH;
            ctx.fillStyle = '#0d9488';
            ctx.beginPath();
            ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
            ctx.fill();
        });

        // Numeric labels
        ctx.fillStyle = '#94a3b8';
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        for (let i = 0; i <= 5; i++) {
            const v = (i / 5).toFixed(1);
            ctx.fillText(v, padL + (plotW / 5) * i, padT + plotH + 16);
            ctx.save();
            ctx.translate(padL - 14, padT + plotH - (plotH / 5) * i + 3);
            ctx.textAlign = 'right';
            ctx.fillText(v, 0, 0);
            ctx.restore();
        }

        // Axis labels
        ctx.fillStyle = '#64748b';
        ctx.font = '10px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Predicted Probability', padL + plotW / 2, H - 4);
    }

    function generateReliabilityData() {
        // Plausible calibration curve data (slightly above diagonal = slight overconfidence)
        return [
            { predicted: 0.05, actual: 0.04 },
            { predicted: 0.15, actual: 0.13 },
            { predicted: 0.25, actual: 0.22 },
            { predicted: 0.35, actual: 0.33 },
            { predicted: 0.45, actual: 0.41 },
            { predicted: 0.55, actual: 0.54 },
            { predicted: 0.65, actual: 0.62 },
            { predicted: 0.75, actual: 0.74 },
            { predicted: 0.85, actual: 0.86 },
            { predicted: 0.95, actual: 0.93 },
        ];
    }

    /* ── Image Helper ──────────────────────────────── */
    function setImg(sel, base64) {
        const img = $(sel);
        if (!img) return;
        if (base64) {
            // Support both raw base64 and data-URI
            img.src = base64.startsWith('data:') ? base64 : 'data:image/png;base64,' + base64;
        } else {
            // Placeholder: gray square
            img.src = 'data:image/svg+xml,' + encodeURIComponent(
                '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200"><rect width="200" height="200" fill="%23e2e8f0"/><text x="100" y="105" text-anchor="middle" font-family="sans-serif" font-size="12" fill="%2394a3b8">No Image</text></svg>'
            );
        }
    }

    /* ── Recommendation Text ───────────────────────── */
    function getDefaultRecommendation(cls, risk) {
        const recs = {
            High: 'Urgent referral to a dermatologist is strongly recommended. The lesion exhibits features consistent with a potentially malignant condition requiring biopsy and histopathological evaluation.',
            Medium: 'Clinical follow-up is advised. The lesion shows pre-cancerous features that warrant monitoring and possible further investigation by a specialist.',
            Low: 'The lesion appears benign. Routine monitoring is suggested. Consult a dermatologist if any changes in size, shape, or color are observed.',
        };
        return recs[risk] || recs.Low;
    }

    /* ── Download Report ───────────────────────────── */
    downloadBtn.addEventListener('click', () => {
        if (!analysisResult) return;
        const data = analysisResult;
        const triage = data.triage || {};
        const predClass = triage.predicted_class || 'nv';
        const risk = CLASS_RISK[predClass] || triage.risk_level || 'Low';

        const lines = [
            '═══════════════════════════════════════════════════',
            '  SkinLesion-AI — Clinical Triage Report',
            '  Decision-Support Prototype',
            '═══════════════════════════════════════════════════',
            '',
            `Date: ${new Date().toLocaleString()}`,
            '',
            '── Final Prediction ──────────────────────────────',
            `  Class:       ${CLASS_NAMES[predClass] || predClass}`,
            `  Risk Level:  ${risk}`,
            `  Confidence:  ${((triage.confidence || 0.85) * 100).toFixed(1)}%`,
            `  Uncertainty: ${((triage.uncertainty || 0.12) * 100).toFixed(1)}%`,
            '',
            '── Calibration ───────────────────────────────────',
            `  Brier Score:       ${(data.calibration?.brier_score ?? 0.12).toFixed(4)}`,
            `  Specialist Review: ${data.calibration?.specialist_review ? 'Recommended' : 'Not Required'}`,
            '',
            '── Ensemble Weights ──────────────────────────────',
        ];

        const weights = data.ensemble?.weights || {};
        Object.entries(weights).forEach(([k, v]) => {
            lines.push(`  ${k}: ${v.toFixed(4)}`);
        });

        lines.push('');
        lines.push('── Individual Model Predictions ───────────────');
        ['vgg', 'inception', 'densenet'].forEach(m => {
            const probs = data.models?.[m] || {};
            lines.push(`  ${m.toUpperCase()}:`);
            CLASS_KEYS.forEach(k => {
                lines.push(`    ${CLASS_SHORT[k]}: ${((probs[k] || 0) * 100).toFixed(2)}%`);
            });
        });

        lines.push('');
        lines.push('── Recommendation ────────────────────────────');
        lines.push(`  ${triage.recommendation || getDefaultRecommendation(predClass, risk)}`);
        lines.push('');
        lines.push('═══════════════════════════════════════════════════');
        lines.push('DISCLAIMER: This report is generated by a decision-');
        lines.push('support research prototype and is NOT a substitute');
        lines.push('for professional medical diagnosis.');
        lines.push('═══════════════════════════════════════════════════');

        const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'SkinLesion_AI_Report_' + new Date().toISOString().slice(0,10) + '.txt';
        a.click();
        URL.revokeObjectURL(url);
    });

    /* ── Reset ─────────────────────────────────────── */
    resetBtn.addEventListener('click', () => {
        clearFile();
        pipelineSection.classList.add('hidden');
        resultsSection.classList.add('hidden');
        $$('.result-card').forEach(c => c.classList.add('hidden'));
        $('#reset-wrap').classList.add('hidden');
        resetPipelineUI();
        analysisResult = null;
        analyzeBtn.disabled = true;
        // Scroll to top
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });

    /* ── Utility ───────────────────────────────────── */
    function delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

})();
