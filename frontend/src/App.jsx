import React from "react";
import { BrowserRouter as Router, Routes, Route } from "react-router-dom";
import Navbar from "./components/Navbar";
import Home from "./pages/Home";
import Detect from "./pages/Detect";
import Federation from "./pages/Federation";
import Analytics from "./pages/Analytics";
import Research from "./pages/Research";
import Privacy from "./pages/Privacy";
import Experiments from "./pages/Experiments";
import Efficiency from "./pages/Efficiency";
import Dataset from "./pages/Dataset";

function App() {
  return (
    <Router>
      <div className="flex flex-col min-h-screen bg-cyber-bg text-slate-100 selection:bg-cyber-accent selection:text-cyber-bg">
        {/* Navbar */}
        <Navbar />

        {/* Page Content */}
        <main className="flex-grow">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/detect" element={<Detect />} />
            <Route path="/dataset" element={<Dataset />} />
            <Route path="/federation" element={<Federation />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/research" element={<Research />} />
            <Route path="/privacy" element={<Privacy />} />
            <Route path="/experiments" element={<Experiments />} />
            <Route path="/efficiency" element={<Efficiency />} />
            {/* Fallback to Home */}
            <Route path="*" element={<Home />} />
          </Routes>
        </main>

        {/* Tech Footer */}
        <footer className="border-t border-cyber-border py-6 bg-cyber-surface/30">
          <div className="max-w-7xl mx-auto px-4 text-center text-[10px] font-mono text-cyber-muted space-y-1">
            <p>🛡️ FedPhish Research Showcase System</p>
            <p>Federated Histogram Gradient Boosting with Differential Privacy & Conformal Bounds</p>
            <p>© {new Date().getFullYear()} FedPhish Core System. All rights reserved.</p>
          </div>
        </footer>
      </div>
    </Router>
  );
}

export default App;
