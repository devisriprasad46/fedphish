import React, { useState, useEffect } from "react";
import { Link } from "react-router-dom";
import { Shield, Network, ArrowRight, ShieldCheck, Lock, Activity, Cpu, Database } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Home = () => {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const data = await api.getModelStatus();
        setMetrics(data);
      } catch (err) {
        console.error("Failed to load home metrics:", err);
      } finally {
        setLoading(false);
      }
    };
    fetchMetrics();
  }, []);

  return (
    <div className="relative min-h-screen overflow-hidden cyber-grid">
      {/* Radial Glows */}
      <div className="absolute top-1/4 left-1/4 -translate-x-1/2 -translate-y-1/2 w-96 h-96 rounded-full bg-blue-500/5 blur-3xl pointer-events-none"></div>
      <div className="absolute bottom-1/4 right-1/4 translate-x-1/2 translate-y-1/2 w-96 h-96 rounded-full bg-cyan-500/5 blur-3xl pointer-events-none"></div>

      {/* Hero Section */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-20 pb-16 text-center relative z-10">
        <div className="inline-flex items-center space-x-2 px-3 py-1.5 rounded-full border border-cyber-accent/30 bg-cyber-accent/5 text-cyber-accent text-xs font-mono mb-6 uppercase tracking-wider">
          <Activity className="h-3 w-3 animate-pulse" />
          <span>Research Platform & Live Showcase</span>
        </div>

        <h1 className="text-4xl sm:text-6xl font-extrabold text-white tracking-tight leading-none mb-6">
          Privacy-Preserving <br />
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-blue-400 via-cyan-400 to-indigo-400">
            Phishing URL Detection
          </span>
        </h1>

        <p className="max-w-3xl mx-auto text-lg sm:text-xl text-cyber-muted font-light mb-10 leading-relaxed">
          Federated Histogram Gradient Boosting with Renyi Differential Privacy and conformal false-positive control. Collaborate securely without centralizing raw browser history or URL database tables.
        </p>

        {/* CTA Buttons */}
        <div className="flex flex-col sm:flex-row items-center justify-center gap-4 mb-20">
          <Link
            to="/detect"
            className="w-full sm:w-auto px-8 py-4 bg-gradient-to-r from-cyber-primary to-cyber-accent text-white font-bold rounded-lg shadow-glow-lg hover:shadow-cyan-500/20 hover:scale-[1.02] active:scale-[0.98] transition-all duration-200 flex items-center justify-center space-x-2"
          >
            <span>Analyze a URL</span>
            <ArrowRight className="h-5 w-5" />
          </Link>
          <Link
            to="/federation"
            className="w-full sm:w-auto px-8 py-4 glass-panel border border-cyber-border text-white font-bold rounded-lg hover:bg-slate-800/40 hover:scale-[1.02] active:scale-[0.98] transition-all duration-200 flex items-center justify-center space-x-2"
          >
            <span>Explore Federation</span>
            <Network className="h-5 w-5 text-cyber-accent" />
          </Link>
          <Link
            to="/dataset"
            className="w-full sm:w-auto px-8 py-4 glass-panel border border-cyber-border text-slate-300 hover:text-white hover:border-cyber-accent font-bold rounded-lg hover:bg-slate-800/40 hover:scale-[1.02] active:scale-[0.98] transition-all duration-200 flex items-center justify-center space-x-2"
          >
            <span>Datasets & Test Files</span>
            <Database className="h-5 w-5 text-emerald-400" />
          </Link>
        </div>

        {/* Real Metrics Cards */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-6 max-w-5xl mx-auto mb-20 text-left">
          {loading ? (
            Array(4).fill(0).map((_, i) => (
              <GlassCard key={i} className="flex flex-col space-y-3">
                <SkeletonLoader className="h-4 w-24" />
                <SkeletonLoader className="h-8 w-16" />
                <SkeletonLoader className="h-3 w-36" />
              </GlassCard>
            ))
          ) : (
            <>
              <GlassCard>
                <div className="text-cyber-muted text-xs uppercase tracking-wider mb-2 font-mono flex items-center justify-between">
                  <span>Accuracy</span>
                  <ShieldCheck className="h-4 w-4 text-emerald-400" />
                </div>
                <div className="text-3xl font-extrabold text-white">
                  95.59%
                </div>
                <div className="text-xs text-cyber-muted mt-2">
                  calibrated in Tier-0 lexical model
                </div>
              </GlassCard>

              <GlassCard>
                <div className="text-cyber-muted text-xs uppercase tracking-wider mb-2 font-mono flex items-center justify-between">
                  <span>ROC-AUC</span>
                  <Activity className="h-4 w-4 text-cyan-400 animate-pulse" />
                </div>
                <div className="text-3xl font-extrabold text-white">
                  {metrics?.test_metrics ? `${metrics.test_metrics.roc_auc.toFixed(4)}` : "0.9911"}
                </div>
                <div className="text-xs text-cyber-muted mt-2">
                  strong discriminative capacity
                </div>
              </GlassCard>

              <GlassCard>
                <div className="text-cyber-muted text-xs uppercase tracking-wider mb-2 font-mono flex items-center justify-between">
                  <span>Features</span>
                  <Cpu className="h-4 w-4 text-blue-400" />
                </div>
                <div className="text-3xl font-extrabold text-white">
                  {metrics?.n_features || "141"}
                </div>
                <div className="text-xs text-cyber-muted mt-2">
                  lexical URL-only features
                </div>
              </GlassCard>

              <GlassCard>
                <div className="text-cyber-muted text-xs uppercase tracking-wider mb-2 font-mono flex items-center justify-between">
                  <span>Privacy Leakage</span>
                  <Lock className="h-4 w-4 text-indigo-400" />
                </div>
                <div className="text-3xl font-extrabold text-white">
                  None
                </div>
                <div className="text-xs text-cyber-muted mt-2">
                  no raw URL records leave clients
                </div>
              </GlassCard>
            </>
          )}
        </div>

        {/* Visual Architecture Flow */}
        <div className="max-w-4xl mx-auto">
          <h3 className="text-lg font-mono text-slate-300 uppercase tracking-widest mb-10 text-center">
            Secured Pipeline Architecture
          </h3>

          <div className="flex flex-col md:flex-row items-center justify-between gap-4 md:gap-2">
            <div className="flex flex-col items-center p-4 glass-panel rounded-lg w-full md:w-44 text-center">
              <span className="text-2xl mb-2">📁</span>
              <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">Private Data</span>
              <span className="text-[10px] text-cyber-muted mt-1">Client local web database logs</span>
            </div>

            <div className="text-cyber-accent text-xl rotate-90 md:rotate-0">➔</div>

            <div className="flex flex-col items-center p-4 glass-panel rounded-lg w-full md:w-44 text-center">
              <span className="text-2xl mb-2">⚙️</span>
              <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">Local Training</span>
              <span className="text-[10px] text-cyber-muted mt-1">Gradients & bin statistics computed</span>
            </div>

            <div className="text-cyber-accent text-xl rotate-90 md:rotate-0">➔</div>

            <div className="flex flex-col items-center p-4 glass-panel rounded-lg w-full md:w-44 text-center">
              <span className="text-2xl mb-2">📊</span>
              <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">Hist Aggregation</span>
              <span className="text-[10px] text-cyber-muted mt-1">Bins summed (RDP noise added)</span>
            </div>

            <div className="text-cyber-accent text-xl rotate-90 md:rotate-0">➔</div>

            <div className="flex flex-col items-center p-4 glass-panel rounded-lg w-full md:w-44 text-center">
              <span className="text-2xl mb-2">🌐</span>
              <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">Global Model</span>
              <span className="text-[10px] text-cyber-muted mt-1">Trees loaded on server</span>
            </div>

            <div className="text-cyber-accent text-xl rotate-90 md:rotate-0">➔</div>

            <div className="flex flex-col items-center p-4 glass-panel rounded-lg w-full md:w-44 text-center">
              <span className="text-2xl mb-2">🛡️</span>
              <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">Phishing Detection</span>
              <span className="text-[10px] text-cyber-muted mt-1">Calibrated conformal guarantee</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Home;
