(() => {
    const form = document.getElementById("generate-form");
    const select = document.getElementById("category-select");
    const button = document.getElementById("generate-btn");
    const ctaLabel = button ? button.querySelector(".cta-label") : null;
    const systemStatus = document.getElementById("system-status");
    const statusText = document.getElementById("status-text");
    const loadingBar = document.getElementById("loading-bar");
    const viewportFrame = document.getElementById("viewport-frame");
    const viewportCode = document.querySelector(".viewport-code");
    const viewportMessage = document.getElementById("viewport-message");
    const hudLeft = document.getElementById("hud-left");
    const hudRight = document.getElementById("hud-right");
    const canvas = document.getElementById("mesh-canvas");

    if (!form || !select || !button || !canvas) {
        return;
    }

    const ctx = canvas.getContext("2d");
    const defaultButtonText = ctaLabel ? ctaLabel.textContent : "Generate 3D Model";

    let meshData = null;
    let animId = null;
    let rotX = -0.35;
    let rotY = 0.6;
    let isDragging = false;
    let lastX = 0;
    let lastY = 0;

    function updateTargetHud() {
        if (!meshData && hudLeft && select.value) {
            hudLeft.textContent = `TARGET: ${select.value.toUpperCase()} · 48³ → 64³`;
        }
    }

    select.addEventListener("change", updateTargetHud);
    updateTargetHud();

    function setLoadingState(isLoading, category) {
        button.disabled = isLoading;
        select.disabled = isLoading;
        button.classList.toggle("is-loading", isLoading);
        button.setAttribute("aria-busy", isLoading ? "true" : "false");

        if (ctaLabel) {
            ctaLabel.textContent = isLoading ? "Generating Mesh..." : defaultButtonText;
        }
        if (loadingBar) {
            loadingBar.classList.toggle("is-active", isLoading);
        }
        if (systemStatus) {
            systemStatus.classList.toggle("is-busy", isLoading);
        }
        if (statusText) {
            statusText.textContent = isLoading ? "GENERATING MESH..." : "SYSTEM READY";
        }
        if (viewportFrame) {
            viewportFrame.classList.toggle("is-loading", isLoading);
            if (isLoading) {
                viewportFrame.classList.remove("has-mesh");
            }
        }
        if (isLoading) {
            if (viewportCode) {
                viewportCode.textContent = "[ + ] GENERATING MESH...";
            }
            if (viewportMessage) {
                viewportMessage.textContent = `Synthesizing ${category} voxel geometry`;
            }
        }
    }

    function extractFilename(contentDisposition, category) {
        if (contentDisposition) {
            const match = contentDisposition.match(/filename\*?=(?:UTF-8'')?["']?([^"';]+)["']?/i);
            if (match && match[1]) {
                return decodeURIComponent(match[1]);
            }
        }
        return `${category}_generated.obj`;
    }

    function triggerDownload(textContent, filename) {
        const blob = new Blob([textContent], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function parseObj(objText) {
        const vertices = [];
        const edgeKeys = new Set();
        const edges = [];
        let faceCount = 0;

        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

        const lines = objText.split(/\r?\n/);
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i].trim();
            if (!line || line.charCodeAt(0) === 35) continue;

            if (line.startsWith("v ")) {
                const parts = line.split(/\s+/);
                if (parts.length >= 4) {
                    const x = parseFloat(parts[1]);
                    const y = parseFloat(parts[2]);
                    const z = parseFloat(parts[3]);
                    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
                        vertices.push([x, y, z]);
                        if (x < minX) minX = x;
                        if (y < minY) minY = y;
                        if (z < minZ) minZ = z;
                        if (x > maxX) maxX = x;
                        if (y > maxY) maxY = y;
                        if (z > maxZ) maxZ = z;
                    }
                }
            } else if (line.startsWith("f ")) {
                const parts = line.split(/\s+/).slice(1);
                const indices = [];
                for (let j = 0; j < parts.length; j++) {
                    const rawIdx = parseInt(parts[j].split("/")[0], 10);
                    if (Number.isFinite(rawIdx)) {
                        const idx = rawIdx > 0 ? rawIdx - 1 : vertices.length + rawIdx;
                        if (idx >= 0 && idx < vertices.length) {
                            indices.push(idx);
                        }
                    }
                }
                if (indices.length >= 2) {
                    faceCount++;
                    for (let j = 0; j < indices.length; j++) {
                        const a = indices[j];
                        const b = indices[(j + 1) % indices.length];
                        const key = a < b ? `${a}:${b}` : `${b}:${a}`;
                        if (!edgeKeys.has(key)) {
                            edgeKeys.add(key);
                            edges.push([a, b]);
                        }
                    }
                }
            }
        }

        if (vertices.length === 0) {
            return null;
        }

        const cx = (minX + maxX) * 0.5;
        const cy = (minY + maxY) * 0.5;
        const cz = (minZ + maxZ) * 0.5;
        const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-5);
        const invScale = 2 / span;

        for (let i = 0; i < vertices.length; i++) {
            vertices[i][0] = (vertices[i][0] - cx) * invScale;
            vertices[i][1] = (vertices[i][1] - cy) * invScale;
            vertices[i][2] = (vertices[i][2] - cz) * invScale;
        }

        // Uniformly stride edges on dense meshes so wireframe stays sharp & 60fps
        const maxEdges = 3200;
        let sampledEdges = edges;
        if (edges.length > maxEdges) {
            sampledEdges = [];
            const step = edges.length / maxEdges;
            for (let i = 0; i < maxEdges; i++) {
                sampledEdges.push(edges[Math.floor(i * step)]);
            }
        }

        return {
            vertices,
            edges: sampledEdges,
            vertexCount: vertices.length,
            faceCount
        };
    }

    function resizeCanvas() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const rect = viewportFrame.getBoundingClientRect();
        canvas.width = Math.max(1, Math.floor(rect.width * dpr));
        canvas.height = Math.max(1, Math.floor(rect.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function renderWireframe() {
        if (!meshData || !ctx) return;

        const rect = viewportFrame.getBoundingClientRect();
        const width = rect.width;
        const height = rect.height;

        ctx.clearRect(0, 0, width, height);

        const cosY = Math.cos(rotY);
        const sinY = Math.sin(rotY);
        const cosX = Math.cos(rotX);
        const sinX = Math.sin(rotX);

        const scale = Math.min(width, height) * 0.34;
        const cx = width * 0.5;
        const cy = height * 0.48;
        const cameraDist = 4.2;

        const { vertices, edges } = meshData;
        const projected = new Array(vertices.length);

        for (let i = 0; i < vertices.length; i++) {
            const v = vertices[i];
            const x1 = v[0] * cosY - v[2] * sinY;
            const z1 = v[0] * sinY + v[2] * cosY;
            const y2 = v[1] * cosX - z1 * sinX;
            const z2 = v[1] * sinX + z1 * cosX;

            const perspective = cameraDist / (cameraDist + z2);
            projected[i] = [
                cx + x1 * scale * perspective,
                cy - y2 * scale * perspective,
                z2
            ];
        }

        ctx.lineWidth = 0.75;
        ctx.strokeStyle = "rgba(230, 232, 235, 0.28)";
        ctx.beginPath();

        for (let i = 0; i < edges.length; i++) {
            const p1 = projected[edges[i][0]];
            const p2 = projected[edges[i][1]];
            if (!p1 || !p2) continue;
            ctx.moveTo(p1[0], p1[1]);
            ctx.lineTo(p2[0], p2[1]);
        }
        ctx.stroke();

        // Highlight front-facing edges subtly using strict #E6E8EB tint
        ctx.strokeStyle = "rgba(230, 232, 235, 0.62)";
        ctx.beginPath();
        for (let i = 0; i < edges.length; i += 2) {
            const p1 = projected[edges[i][0]];
            const p2 = projected[edges[i][1]];
            if (!p1 || !p2) continue;
            if ((p1[2] + p2[2]) * 0.5 < -0.15) {
                ctx.moveTo(p1[0], p1[1]);
                ctx.lineTo(p2[0], p2[1]);
            }
        }
        ctx.stroke();
    }

    function animate() {
        if (!meshData) return;
        if (!isDragging) {
            rotY += 0.0055;
        }
        renderWireframe();
        animId = requestAnimationFrame(animate);
    }

    function startPreview(parsed, filename) {
        if (animId) {
            cancelAnimationFrame(animId);
            animId = null;
        }
        meshData = parsed;
        resizeCanvas();
        viewportFrame.classList.add("has-mesh");

        if (hudLeft) {
            hudLeft.textContent = `VERTS: ${parsed.vertexCount.toLocaleString()} · FACES: ${parsed.faceCount.toLocaleString()}`;
        }
        if (hudRight) {
            hudRight.textContent = filename.toUpperCase();
        }
        animate();
    }

    viewportFrame.addEventListener("pointerdown", (e) => {
        if (!meshData) return;
        isDragging = true;
        lastX = e.clientX;
        lastY = e.clientY;
        viewportFrame.setPointerCapture(e.pointerId);
    });

    viewportFrame.addEventListener("pointermove", (e) => {
        if (!isDragging || !meshData) return;
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        rotY += dx * 0.01;
        rotX = Math.max(-1.4, Math.min(1.4, rotX + dy * 0.01));
    });

    viewportFrame.addEventListener("pointerup", () => {
        isDragging = false;
    });

    viewportFrame.addEventListener("pointercancel", () => {
        isDragging = false;
    });

    window.addEventListener("resize", () => {
        if (meshData) {
            resizeCanvas();
            renderWireframe();
        }
    });

    form.addEventListener("submit", async (event) => {
        event.preventDefault();

        const category = select.value ? select.value.trim().toLowerCase() : "";
        if (!category) return;

        // Capture form payload before setLoadingState() disables <select>
        const payload = new URLSearchParams(new FormData(form));
        payload.set("category", category);

        setLoadingState(true, category);

        try {
            const response = await fetch(form.getAttribute("action") || window.location.pathname, {
                method: "POST",
                headers: {
                    "Content-Type": "application/x-www-form-urlencoded"
                },
                body: payload.toString()
            });

            if (!response.ok) {
                const errText = await response.text();
                throw new Error(errText || `HTTP ${response.status}`);
            }

            const objText = await response.text();
            const filename = extractFilename(response.headers.get("Content-Disposition"), category);
            triggerDownload(objText, filename);

            const parsed = parseObj(objText);
            setLoadingState(false, category);

            if (parsed) {
                startPreview(parsed, filename);
            } else {
                if (viewportCode) viewportCode.textContent = "[ + ] MESH EXPORTED";
                if (viewportMessage) viewportMessage.textContent = `Downloaded ${filename}`;
            }
        } catch (err) {
            setLoadingState(false, category);
            if (statusText) statusText.textContent = "GENERATION FAILED";
            if (viewportCode) viewportCode.textContent = "[ ! ] ENGINE ERROR";
            if (viewportMessage) {
                viewportMessage.textContent = err && err.message ? err.message : "Unable to generate 3D model";
            }
        }
    });
})();
