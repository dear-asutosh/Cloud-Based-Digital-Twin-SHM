/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        twin: {
          bg: "#0B0F17",
          card: "#121826",
          border: "#1F293D",
          accent: "#2563EB",
          healthy: "#10B981",
          alert: "#EF4444",
          warning: "#F59E0B",
          muted: "#94A3B8"
        }
      }
    },
  },
  plugins: [],
}

