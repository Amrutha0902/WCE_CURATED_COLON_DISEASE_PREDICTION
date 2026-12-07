document.querySelectorAll("[data-password-toggle]").forEach((button) => {
    const field = document.getElementById(button.dataset.passwordToggle);
    if (!field) return;

    const label = field.id.includes("confirm")
        ? "confirmation password"
        : "password";

    function updateLabel() {
        button.textContent =
            (field.type === "password" ? "Show " : "Hide ") + label;
    }

    updateLabel();
    button.hidden = false;

    button.addEventListener("click", () => {
        field.type = field.type === "password" ? "text" : "password";
        updateLabel();
    });

    window.addEventListener("pagehide", () => {
        field.type = "password";
        updateLabel();
    });
});
