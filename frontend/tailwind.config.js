/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        cyber: {
          bg: "#070B14",
          surface: "#0B1020",
          card: "#111827",
          border: "#172033",
          primary: "#3B82F6",
          accent: "#06B6D4",
          success: "#22C55E",
          warning: "#F59E0B",
          danger: "#EF4444",
          text: "#F8FAFC",
          muted: "#94A3B8"
        }
      },
      fontFamily: {
        sans: ["Inter", "sans-serif"],
      },
      boxShadow: {
        glow: "0 0 15px rgba(6, 182, 212, 0.15)",
        "glow-lg": "0 0 25px rgba(6, 182, 212, 0.25)",
        "glow-red": "0 0 20px rgba(239, 68, 68, 0.3)",
        "glow-green": "0 0 20px rgba(34, 197, 94, 0.3)",
        "glow-yellow": "0 0 20px rgba(245, 158, 11, 0.3)",
      }
    },
  },
  plugins: [],
}
