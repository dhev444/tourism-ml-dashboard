document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".book-trigger").forEach((button) => {
    button.addEventListener("click", () => {
      const form = document.getElementById(`booking-${button.dataset.tour}`);
      form.classList.toggle("hidden");
      button.textContent = form.classList.contains("hidden") ? "Book this trip ↗" : "Choose your date ↑";
    });
  });

  const launch = document.getElementById("chat-launch");
  const panel = document.getElementById("chat-panel");
  const close = document.getElementById("chat-close");
  launch.addEventListener("click", () => panel.classList.toggle("hidden"));
  close.addEventListener("click", () => panel.classList.add("hidden"));

  const chatForm = document.getElementById("chat-form");
  chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = document.getElementById("chat-input");
    const messages = document.getElementById("chat-messages");
    const message = input.value.trim();
    if (!message) return;
    const userMessage = document.createElement("p");
    userMessage.className = "user-message";
    userMessage.textContent = message;
    messages.append(userMessage);
    input.value = "";
    try {
      const response = await fetch(`/api/chat?message=${encodeURIComponent(message)}`);
      if (!response.ok) throw new Error("Chat service is unavailable.");
      const data = await response.json();
      const reply = document.createElement("p");
      reply.className = "bot-message";
      reply.textContent = data.answer;
      messages.append(reply);
    } catch (error) {
      const reply = document.createElement("p");
      reply.className = "bot-message";
      reply.textContent = error.message;
      messages.append(reply);
    }
    messages.scrollTop = messages.scrollHeight;
  });

  const forecast = document.getElementById("forecast-button");
  if (forecast) {
    forecast.addEventListener("click", async () => {
      const output = document.getElementById("forecast-result");
      output.textContent = "Calculating...";
      try {
        const response = await fetch("/api/forecast");
        if (!response.ok) throw new Error("Could not load forecast.");
        const result = await response.json();
        output.textContent = `Estimated bookings tomorrow: ${result.predicted_bookings_next_day} (based on recent daily totals).`;
      } catch (error) {
        output.textContent = error.message;
      }
    });
  }
});
