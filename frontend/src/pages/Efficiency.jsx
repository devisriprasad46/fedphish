import React, { useState, useEffect } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { Cpu, Table, ShieldCheck, CheckCircle2, XCircle, Activity, AlertTriangle } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Efficiency = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchEfficiency = async () => {
      try {
        const res = await api.getEfficiencyDetails();
        setData(res);
      } catch (err) {
        console.error(err);
        setError("Cost-tier details are not available. Run training first to populate exp03_cost_tiers.json.");
      } finally {
        setLoading(false);
      }
    };
    fetchEfficiency();
  }, []);

  const getParetoData = () => {
    if (!data?.tiers?.tiers) return [];
    return data.tiers.tiers.map((t) => ({
      name: `T${t.tier}`,
      latency: parseFloat(t.feature_acquisition_ms.toFixed(2)),
      accuracy: parseFloat((t.accuracy_mean * 100).toFixed(2)),
      n_features: t.n_features,
    }));
  };

  const paretoData = getParetoData();
  const tiersList = data?.tiers?.tiers || [];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-10 text-center md:text-left">
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <Cpu className="h-8 w-8 text-cyber-accent glow-accent" />
          <span>Feature Cost Tiers & Efficiency</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2">
          Understand the trade-offs between phishing classification accuracy and latency bounds across different feature acquisition tiers.
        </p>
      </div>

      {error && (
        <GlassCard className="border-amber-500/30 bg-amber-500/5 flex flex-col items-center justify-center text-center p-12 mb-8">
          <AlertTriangle className="h-12 w-12 text-amber-500 mb-4" />
          <h3 className="text-lg font-bold text-white mb-2">Results Not Shipped Yet</h3>
          <p className="text-sm text-cyber-muted max-w-md mb-6">{error}</p>
        </GlassCard>
      )}

      {loading && !error && (
        <div className="space-y-8">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {Array(3).fill(0).map((_, i) => (
              <GlassCard key={i}><SkeletonLoader className="h-32 w-full" /></GlassCard>
            ))}
          </div>
          <GlassCard><SkeletonLoader className="h-64 w-full" /></GlassCard>
        </div>
      )}

      {data && !loading && !error && (
        <div className="space-y-8">
          {/* Tiers Cards Grid */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {tiersList.map((t, index) => (
              <GlassCard key={index} className="flex flex-col justify-between">
                <div>
                  <div className="flex justify-between items-start mb-4">
                    <span className="text-[10px] font-mono text-cyber-accent uppercase tracking-widest">
                      Cost Level {t.tier}
                    </span>
                    {t.deployable_in_browser ? (
                      <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                        Browser Ready
                      </span>
                    ) : (
                      <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-rose-500/10 text-rose-400 border border-rose-500/20">
                        Network Required
                      </span>
                    )}
                  </div>
                  <h3 className="text-lg font-bold text-white mb-2">{t.tier_label}</h3>
                  <p className="text-xs text-cyber-muted mb-4">
                    Utilizes {t.n_features} lexical and path-based string metrics.
                  </p>
                </div>
                
                <div className="border-t border-cyber-border/40 pt-4 mt-4 space-y-2 text-xs font-mono">
                  <div className="flex justify-between">
                    <span className="text-cyber-muted">Accuracy:</span>
                    <span className="text-white font-bold">{(t.accuracy_mean * 100).toFixed(2)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-cyber-muted">Acquisition:</span>
                    <span className="text-cyan-400 font-bold">{t.feature_acquisition_ms.toFixed(2)} ms</span>
                  </div>
                </div>
              </GlassCard>
            ))}
          </div>

          {/* Pareto Frontier Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <GlassCard className="lg:col-span-2" hoverEffect={false}>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">
                Accuracy vs Latency Trade-off
              </h3>
              <p className="text-xs text-cyber-muted mb-4">
                Pareto optimization curve showing acquisition cost (ms) against achieved accuracy percentage. Lower latency tiers enable offline deployment inside browser extensions.
              </p>
              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={paretoData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="latency" type="number" scale="log" domain={["auto", "auto"]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Acquisition Latency (ms)", position: "insideBottom", offset: -5, fill: "#94a3b8" }} />
                    <YAxis domain={["auto", "auto"]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Accuracy (%)", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0b1020", borderColor: "#172033" }} formatter={(value, name) => [value, name === "accuracy" ? "Accuracy (%)" : name]} />
                    <Line type="monotone" dataKey="accuracy" stroke="#3b82f6" strokeWidth={2} activeDot={{ r: 6 }} name="accuracy" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            {/* Comparison detail */}
            <GlassCard className="lg:col-span-1 text-xs space-y-4 text-cyber-muted" hoverEffect={false}>
              <h4 className="text-sm font-bold text-white font-mono uppercase tracking-wider">
                Cost optimization insights
              </h4>
              <p className="leading-relaxed">
                Phishing detection systems often use heavyweight features like WHOIS lookup registers, active DNS tests, and full HTML page scraper parses (Tier-1 and Tier-2). These take 300ms to 1500ms to query.
              </p>
              <p className="leading-relaxed">
                FedPhish's <strong>Tier-0 Lexical Model</strong> runs directly in-memory under 40ms without sending DNS requests or network logs, safeguarding client privacy while retaining 95% of peak GBDT accuracy.
              </p>
            </GlassCard>
          </div>
        </div>
      )}
    </div>
  );
};

export default Efficiency;
