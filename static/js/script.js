/**
 * script.js
 * Client-side validation, password visibility toggle, recommendation presets,
 * and booking history filtering for the AI-Based Crop Recommendation System.
 */

document.addEventListener("DOMContentLoaded", () => {
    // 1. Bootstrap 5 form validation
    const forms = document.querySelectorAll(".needs-validation");
    forms.forEach((form) => {
        form.addEventListener("submit", (event) => {
            // Custom confirm-password check if present
            const pwd = form.querySelector("[data-password-main]");
            const confirmPwd = form.querySelector("[data-password-confirm]");
            if (pwd && confirmPwd) {
                if (confirmPwd.value !== pwd.value) {
                    confirmPwd.setCustomValidity("Passwords do not match.");
                } else {
                    confirmPwd.setCustomValidity("");
                }
            }

            if (!form.checkValidity()) {
                event.preventDefault();
                event.stopPropagation();
            }
            form.classList.add("was-validated");
        });
    });

    // Live match check while typing confirm password
    document.querySelectorAll("[data-password-confirm]").forEach((confirmInput) => {
        confirmInput.addEventListener("input", () => {
            const form = confirmInput.closest("form");
            const mainInput = form ? form.querySelector("[data-password-main]") : null;
            if (mainInput && confirmInput.value !== mainInput.value) {
                confirmInput.setCustomValidity("Passwords do not match.");
            } else {
                confirmInput.setCustomValidity("");
            }
        });
    });

    // 2. Password visibility toggles
    document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const targetId = btn.getAttribute("data-toggle-password");
            const input = document.getElementById(targetId);
            if (!input) return;

            const icon = btn.querySelector("i");
            if (input.type === "password") {
                input.type = "text";
                if (icon) {
                    icon.classList.remove("bi-eye");
                    icon.classList.add("bi-eye-slash");
                }
            } else {
                input.type = "password";
                if (icon) {
                    icon.classList.remove("bi-eye-slash");
                    icon.classList.add("bi-eye");
                }
            }
        });
    });

    // 3. Auto-dismiss flash alerts after 6 seconds
    document.querySelectorAll(".alert.auto-dismiss").forEach((alertEl) => {
        setTimeout(() => {
            const bsAlert = bootstrap.Alert.getOrCreateInstance(alertEl);
            bsAlert.close();
        }, 6000);
    });

    // 4. Sample soil preset buttons on AI Crop Recommendation page
    const presets = {
        rice: {
            nitrogen: 85,
            phosphorus: 48,
            potassium: 40,
            temperature: 23.5,
            humidity: 82.5,
            ph: 6.4,
            rainfall: 225,
            soil_type: "Alluvial Soil",
            location: "Kaveri Delta, Tamil Nadu",
        },
        cotton: {
            nitrogen: 118,
            phosphorus: 45,
            potassium: 20,
            temperature: 24.5,
            humidity: 79.0,
            ph: 7.0,
            rainfall: 78,
            soil_type: "Black Soil",
            location: "Nagpur, Maharashtra",
        },
        chickpea: {
            nitrogen: 40,
            phosphorus: 68,
            potassium: 80,
            temperature: 19.0,
            humidity: 17.0,
            ph: 7.3,
            rainfall: 78,
            soil_type: "Loamy Soil",
            location: "Indore, Madhya Pradesh",
        },
        coffee: {
            nitrogen: 102,
            phosphorus: 28,
            potassium: 30,
            temperature: 25.5,
            humidity: 60.0,
            ph: 6.6,
            rainfall: 162,
            soil_type: "Laterite Soil",
            location: "Coorg, Karnataka",
        },
    };

    document.querySelectorAll("[data-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const key = btn.getAttribute("data-preset");
            const data = presets[key];
            if (!data) return;

            Object.entries(data).forEach(([fieldName, value]) => {
                const field = document.getElementById(fieldName);
                if (field) {
                    field.value = value;
                }
            });
        });
    });

    // 5. Booking History Search & Status Filter
    const searchInput = document.getElementById("bookingSearchInput");
    const statusFilter = document.getElementById("bookingStatusFilter");
    const bookingRows = document.querySelectorAll(".booking-row");

    function filterBookings() {
        if (!bookingRows.length) return;
        const query = (searchInput ? searchInput.value : "").trim().toLowerCase();
        const status = (statusFilter ? statusFilter.value : "all").toLowerCase();

        bookingRows.forEach((row) => {
            const rowText = row.textContent.toLowerCase();
            const rowStatus = (row.getAttribute("data-status") || "").toLowerCase();
            const matchesQuery = !query || rowText.includes(query);
            const matchesStatus = status === "all" || rowStatus === status;
            row.style.display = matchesQuery && matchesStatus ? "" : "none";
        });
    }

    if (searchInput) searchInput.addEventListener("input", filterBookings);
    if (statusFilter) statusFilter.addEventListener("change", filterBookings);

    // 6. Plant Disease Detection: Live Camera Capture, Upload Preview & Sample Leaf Test
    const videoEl = document.getElementById("cameraVideo");
    const canvasEl = document.getElementById("cameraCanvas");
    const capturedPreview = document.getElementById("capturedPreview");
    const cameraPlaceholder = document.getElementById("cameraPlaceholder");
    const cameraGuide = document.getElementById("cameraGuide");
    const cameraStatusAlert = document.getElementById("cameraStatusAlert");

    const startCameraBtn = document.getElementById("startCameraBtn");
    const capturePhotoBtn = document.getElementById("capturePhotoBtn");
    const switchCameraBtn = document.getElementById("switchCameraBtn");
    const retakePhotoBtn = document.getElementById("retakePhotoBtn");
    const stopCameraBtn = document.getElementById("stopCameraBtn");

    const capturedImageInput = document.getElementById("captured_image");
    const sampleImageInput = document.getElementById("sample_image");
    const fileUploadInput = document.getElementById("leaf_image");
    const uploadPreviewWrap = document.getElementById("uploadPreviewWrap");
    const uploadPreviewImg = document.getElementById("uploadPreviewImg");
    const diseaseForm = document.getElementById("diseaseForm");

    let activeStream = null;
    let facingMode = "environment";

    function showCameraError(msg) {
        if (!cameraStatusAlert) return;
        cameraStatusAlert.textContent = msg;
        cameraStatusAlert.classList.remove("d-none");
    }

    function clearCameraError() {
        if (!cameraStatusAlert) return;
        cameraStatusAlert.classList.add("d-none");
        cameraStatusAlert.textContent = "";
    }

    function stopMediaStream() {
        if (activeStream) {
            activeStream.getTracks().forEach((track) => track.stop());
            activeStream = null;
        }
        if (videoEl) {
            videoEl.srcObject = null;
            videoEl.classList.add("d-none");
        }
        if (cameraGuide) cameraGuide.classList.add("d-none");
    }

    async function startCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showCameraError(
                "Camera API is not available in this browser context. Please use Upload Image instead."
            );
            return;
        }
        clearCameraError();
        stopMediaStream();

        try {
            activeStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
                audio: false,
            });
            videoEl.srcObject = activeStream;
            videoEl.classList.remove("d-none");
            if (capturedPreview) capturedPreview.classList.add("d-none");
            if (cameraPlaceholder) cameraPlaceholder.classList.add("d-none");
            if (cameraGuide) cameraGuide.classList.remove("d-none");

            if (startCameraBtn) startCameraBtn.classList.add("d-none");
            if (capturePhotoBtn) capturePhotoBtn.classList.remove("d-none");
            if (switchCameraBtn) switchCameraBtn.classList.remove("d-none");
            if (stopCameraBtn) stopCameraBtn.classList.remove("d-none");
            if (retakePhotoBtn) retakePhotoBtn.classList.add("d-none");
        } catch (err) {
            showCameraError(
                "Unable to access camera (" +
                    (err.message || err.name) +
                    "). Please allow camera permission or switch to Upload Image."
            );
        }
    }

    if (startCameraBtn) {
        startCameraBtn.addEventListener("click", startCamera);
    }

    if (switchCameraBtn) {
        switchCameraBtn.addEventListener("click", () => {
            facingMode = facingMode === "environment" ? "user" : "environment";
            startCamera();
        });
    }

    if (capturePhotoBtn) {
        capturePhotoBtn.addEventListener("click", () => {
            if (!videoEl || !canvasEl || !activeStream) return;
            const width = videoEl.videoWidth || 640;
            const height = videoEl.videoHeight || 480;
            canvasEl.width = width;
            canvasEl.height = height;
            const ctx = canvasEl.getContext("2d");
            ctx.drawImage(videoEl, 0, 0, width, height);

            const dataUrl = canvasEl.toDataURL("image/jpeg", 0.92);
            if (capturedImageInput) capturedImageInput.value = dataUrl;
            if (sampleImageInput) sampleImageInput.value = "";
            if (fileUploadInput) fileUploadInput.value = "";

            if (capturedPreview) {
                capturedPreview.src = dataUrl;
                capturedPreview.classList.remove("d-none");
            }
            stopMediaStream();

            capturePhotoBtn.classList.add("d-none");
            if (switchCameraBtn) switchCameraBtn.classList.add("d-none");
            if (stopCameraBtn) stopCameraBtn.classList.add("d-none");
            if (retakePhotoBtn) retakePhotoBtn.classList.remove("d-none");
        });
    }

    if (retakePhotoBtn) {
        retakePhotoBtn.addEventListener("click", () => {
            if (capturedImageInput) capturedImageInput.value = "";
            startCamera();
        });
    }

    if (stopCameraBtn) {
        stopCameraBtn.addEventListener("click", () => {
            stopMediaStream();
            if (cameraPlaceholder) cameraPlaceholder.classList.remove("d-none");
            if (startCameraBtn) startCameraBtn.classList.remove("d-none");
            if (capturePhotoBtn) capturePhotoBtn.classList.add("d-none");
            if (switchCameraBtn) switchCameraBtn.classList.add("d-none");
            stopCameraBtn.classList.add("d-none");
        });
    }

    if (fileUploadInput) {
        fileUploadInput.addEventListener("change", () => {
            const file = fileUploadInput.files && fileUploadInput.files[0];
            if (!file) {
                if (uploadPreviewWrap) uploadPreviewWrap.classList.add("d-none");
                return;
            }
            if (capturedImageInput) capturedImageInput.value = "";
            if (sampleImageInput) sampleImageInput.value = "";
            const reader = new FileReader();
            reader.onload = (e) => {
                if (uploadPreviewImg && uploadPreviewWrap) {
                    uploadPreviewImg.src = e.target.result;
                    uploadPreviewWrap.classList.remove("d-none");
                }
            };
            reader.readAsDataURL(file);
        });
    }

    // Switching to Upload tab stops active webcam
    const uploadTabBtn = document.getElementById("tab-upload-btn");
    if (uploadTabBtn) {
        uploadTabBtn.addEventListener("shown.bs.tab", () => {
            if (activeStream) {
                stopMediaStream();
                if (cameraPlaceholder) cameraPlaceholder.classList.remove("d-none");
                if (startCameraBtn) startCameraBtn.classList.remove("d-none");
                if (capturePhotoBtn) capturePhotoBtn.classList.add("d-none");
                if (switchCameraBtn) switchCameraBtn.classList.add("d-none");
                if (stopCameraBtn) stopCameraBtn.classList.add("d-none");
            }
        });
    }

    // Quick sample leaf buttons submit directly
    document.querySelectorAll(".sample-leaf-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            if (!diseaseForm || !sampleImageInput) return;
            sampleImageInput.value = btn.getAttribute("data-sample") || "";
            if (capturedImageInput) capturedImageInput.value = "";
            if (fileUploadInput) fileUploadInput.value = "";
            diseaseForm.submit();
        });
    });

    window.addEventListener("beforeunload", stopMediaStream);

    // 7. Agriculture Experts: Live Conversation & Notification Updates
    const chatBox = document.getElementById("expertChatMessages");
    const expertForm = document.getElementById("expertMessageForm");
    const expertMsgInput = document.getElementById("expertMessageInput");
    const expertSubjectInput = document.getElementById("expertSubjectInput");
    const sendExpertBtn = document.getElementById("sendExpertMsgBtn");
    const navbarBadge = document.getElementById("navbarNotificationBadge");
    const navbarList = document.getElementById("navbarNotificationList");
    const toastEl = document.getElementById("expertNotificationToast");
    const toastTitleEl = document.getElementById("expertToastTitle");
    const toastBodyEl = document.getElementById("expertToastBody");

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function scrollChatToBottom() {
        if (chatBox) {
            chatBox.scrollTop = chatBox.scrollHeight;
        }
    }
    scrollChatToBottom();

    document.querySelectorAll(".quick-expert-prompt").forEach((chip) => {
        chip.addEventListener("click", () => {
            if (!expertMsgInput) return;
            expertMsgInput.value = chip.getAttribute("data-prompt") || "";
            expertMsgInput.focus();
        });
    });

    function updateNotificationBadge(count) {
        if (!navbarBadge) return;
        if (count > 0) {
            navbarBadge.textContent = count;
            navbarBadge.classList.remove("d-none");
        } else {
            navbarBadge.textContent = "0";
            navbarBadge.classList.add("d-none");
        }
    }

    async function refreshNotificationsDropdown() {
        try {
            const resp = await fetch("/api/notifications", {
                headers: { "X-Requested-With": "XMLHttpRequest" },
            });
            if (!resp.ok) return;
            const data = await resp.json();
            updateNotificationBadge(data.unread_count || 0);
            if (!navbarList || !Array.isArray(data.notifications)) return;
            if (data.notifications.length === 0) {
                navbarList.innerHTML =
                    '<div class="p-4 text-center text-muted small">' +
                    '<i class="bi bi-bell-slash d-block fs-4 mb-1 opacity-50"></i>No notifications yet.</div>';
                return;
            }
            navbarList.innerHTML = data.notifications
                .map((n) => {
                    const readUrl = `/notifications/${n.id}/read?next=${encodeURIComponent(n.link_url || "/experts")}`;
                    return (
                        `<a href="${readUrl}" class="dropdown-item py-2 px-3 border-bottom notification-item ${n.is_read ? "" : "notification-unread"}">` +
                        `<div class="d-flex justify-content-between align-items-start gap-2">` +
                        `<div class="fw-semibold small text-dark text-wrap">${escapeHtml(n.title)}</div>` +
                        `${n.is_read ? "" : '<span class="badge bg-success rounded-pill" style="font-size: 0.6rem;">New</span>'}` +
                        `</div>` +
                        `<div class="small text-muted text-wrap mt-1" style="font-size: 0.78rem;">${escapeHtml(n.message)}</div>` +
                        `<div class="text-muted mt-1" style="font-size: 0.7rem;"><i class="bi bi-clock me-1"></i>${escapeHtml(n.created_at || "")}</div>` +
                        `</a>`
                    );
                })
                .join("");
        } catch (_err) {
            // Silent fallback if offline or page navigating
        }
    }

    if (expertForm) {
        expertForm.addEventListener("submit", async (event) => {
            event.preventDefault();
            if (!expertMsgInput) return;
            const messageText = expertMsgInput.value.trim();
            const subjectText = expertSubjectInput ? expertSubjectInput.value.trim() : "";
            if (messageText.length < 2) {
                expertMsgInput.focus();
                return;
            }

            if (sendExpertBtn) sendExpertBtn.disabled = true;

            try {
                const resp = await fetch(expertForm.action, {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                        "X-Requested-With": "XMLHttpRequest",
                        Accept: "application/json",
                    },
                    body: JSON.stringify({
                        subject: subjectText,
                        message: messageText,
                    }),
                });
                const data = await resp.json();
                if (!resp.ok || !data.ok) {
                    throw new Error(data.error || "Failed to send message.");
                }

                const placeholder = document.getElementById("emptyChatPlaceholder");
                if (placeholder) placeholder.remove();

                if (chatBox) {
                    const userBubble = document.createElement("div");
                    userBubble.className = "chat-bubble-row chat-row-user mb-3";
                    userBubble.innerHTML =
                        `<div class="chat-bubble chat-bubble-user">` +
                        `<div class="d-flex justify-content-between align-items-center gap-3 mb-1">` +
                        `<span class="fw-bold small"><i class="bi bi-person-fill me-1"></i>You</span>` +
                        `<span class="chat-time">${escapeHtml(data.user_message.created_at)}</span>` +
                        `</div>` +
                        `${data.user_message.subject ? `<div class="small fw-semibold opacity-75 mb-1">Topic: ${escapeHtml(data.user_message.subject)}</div>` : ""}` +
                        `<div class="small mb-0">${escapeHtml(data.user_message.message)}</div>` +
                        `</div>`;
                    chatBox.appendChild(userBubble);

                    const expertBubble = document.createElement("div");
                    expertBubble.className = "chat-bubble-row chat-row-expert mb-3";
                    expertBubble.innerHTML =
                        `<div class="chat-bubble chat-bubble-expert">` +
                        `<div class="d-flex justify-content-between align-items-center gap-3 mb-1">` +
                        `<span class="fw-bold small"><i class="bi bi-patch-check-fill text-success me-1"></i>${escapeHtml(data.expert_reply.expert_name)}</span>` +
                        `<span class="chat-time">${escapeHtml(data.expert_reply.created_at)}</span>` +
                        `</div>` +
                        `<div class="small mb-0">${escapeHtml(data.expert_reply.message)}</div>` +
                        `</div>`;
                    chatBox.appendChild(expertBubble);
                    scrollChatToBottom();
                }

                expertMsgInput.value = "";
                await refreshNotificationsDropdown();

                const pageNotifList = document.getElementById("notificationsPageList");
                if (pageNotifList && data.notification) {
                    const emptyBox = pageNotifList.querySelector(".text-center");
                    if (emptyBox) emptyBox.remove();
                    const item = document.createElement("div");
                    item.className = "p-3 rounded-4 border d-flex flex-wrap justify-content-between align-items-center gap-3 bg-success-subtle border-success-subtle";
                    const readHref = `/notifications/${data.notification.id}/read?next=${encodeURIComponent(data.notification.link_url || "/experts")}`;
                    item.innerHTML =
                        `<div class="d-flex align-items-start gap-3">` +
                        `<span class="stat-icon-box flex-shrink-0" style="width:42px;height:42px;font-size:1.1rem;"><i class="bi bi-chat-left-text"></i></span>` +
                        `<div>` +
                        `<div class="d-flex align-items-center gap-2 flex-wrap">` +
                        `<span class="fw-bold text-dark">${escapeHtml(data.notification.title)}</span>` +
                        `<span class="badge bg-success rounded-pill">Unread</span>` +
                        `</div>` +
                        `<p class="small text-muted mb-1 mt-1">${escapeHtml(data.notification.message)}</p>` +
                        `<div class="small text-muted" style="font-size: 0.75rem;"><i class="bi bi-clock me-1"></i>Just now &bull; <span class="text-success fw-semibold">${escapeHtml(data.expert_reply.expert_name)}</span></div>` +
                        `</div></div>` +
                        `<div class="d-flex gap-2"><a href="${readHref}" class="btn btn-agro btn-sm rounded-pill px-3">Open Conversation</a></div>`;
                    pageNotifList.prepend(item);
                }

                if (toastEl && window.bootstrap && window.bootstrap.Toast) {
                    if (toastTitleEl) toastTitleEl.textContent = data.notification.title;
                    if (toastBodyEl) toastBodyEl.textContent = data.notification.message;
                    const toast = window.bootstrap.Toast.getOrCreateInstance(toastEl, { delay: 6000 });
                    toast.show();
                }
            } catch (err) {
                alert(err.message || "Unable to send message right now.");
            } finally {
                if (sendExpertBtn) sendExpertBtn.disabled = false;
            }
        });
    }
});
