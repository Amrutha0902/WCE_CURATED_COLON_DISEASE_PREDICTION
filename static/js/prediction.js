const form = document.getElementById("prediction-form");
const fileInput = document.getElementById("upload_file");
const preview = document.getElementById("out");
const submitButton = document.getElementById("submitBtn");
const status = document.getElementById("prediction-status");

let submitting = false;
let previewUrl = null;

function clearPreview() {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    preview.removeAttribute("src");
    preview.hidden = true;
}

function updatePreview() {
    clearPreview();

    const file = fileInput.files[0];
    if (!file) return;

    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
}

fileInput.addEventListener("change", updatePreview);

form.addEventListener("submit", (event) => {
    if (submitting || !fileInput.files.length) {
        event.preventDefault();
        return;
    }

    submitting = true;
    submitButton.disabled = true;
    submitButton.value = "Processing...";
    status.textContent = "Processing your image. Please wait.";
});

window.addEventListener("pageshow", () => {
    submitting = false;
    submitButton.disabled = false;
    submitButton.value = "Predict";
    status.textContent = "";
    updatePreview();
});

window.addEventListener("pagehide", clearPreview);
