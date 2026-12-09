import React, { useState, useEffect } from "react";
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { Lock, Eye, AlertTriangle, HelpCircle, Activity } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Privacy = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchPrivacy = async () => {
      try {
        const res = await api.getPrivacyDetails();
        setData(res);
      } catch (err) {
        console.error(err);
        setError("Privacy data is not available. Run training first to populate exp04_privacy.json.");
      } finally {
        setLoading(false);
      }
    };
    fetchPrivacy();
  }, []);

  const getPrivacyCurveData = () => {
    if (!data?.privacy_utility) return [];
    return data.privacy_utility
      .filter((r) => r.epsilon !== null && isFinite(r.epsilon))
      .map((r) => ({
        epsilon: parseFloat(r.epsilon.toFixed(2)),
        accuracy: parseFloat((r.accuracy * 100).toFixed(2)),
        roc_auc: parseFloat(r.roc_auc.toFixed(4)),
        noise: r.noise_multiplier,
      }))
      .sort((a, b) => a.epsilon - b.epsilon);
  };

  const getAttackData = () => {
    if (!data?.membership_inference) return [];
    return data.membership_inference.map((a) => ({
      protocol: a.protocol,
      auc: parseFloat(a.loss_attack_auc.toFixed(4)),
      advantage: parseFloat((a.loss_attack_auc - 0.5).toFixed(4)),
    }));
  };

  const curveData = getPrivacyCurveData();
  const attackData = getAttackData();
  const operating = data?.practical_operating_point;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-10 text-center md:text-left">
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <Lock className="h-8 w-8 text-cyber-accent glow-accent" />
          <span>Privacy Center & Differential Privacy</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2">
          Inspect Renyi Differential Privacy (RDP) accounting, noise injection trade-offs, and client membership leakage vulnerabilities.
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
              <GlassCard key={i}>
                <SkeletonLoader className="h-4 w-20 mb-2" />
                <SkeletonLoader className="h-8 w-16" />
              </GlassCard>
            ))}
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <GlassCard><SkeletonLoader className="h-64 w-full" /></GlassCard>
            <GlassCard><SkeletonLoader className="h-64 w-full" /></GlassCard>
          </div>
        </div>
      )}

      {data && !loading && !error && (
        <div className="space-y-8">
          {/* Operating metrics row */}
          {operating && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">
                  Epsilon Budget (ε)
                </span>
                <span className="text-3xl font-extrabold text-white">
                  {operating.epsilon !== null ? `ε = ${operating.epsilon.toFixed(2)}` : "no guarantee"}
                </span>
                <span className="text-[10px] text-cyber-muted block mt-1">
                  at δ = {data?.accounting?.delta || "1e-5"} Renyi bound
                </span>
              </GlassCard>

              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">
                  Accuracy at Budget
                </span>
                <span className="text-3xl font-extrabold text-white">
                  {(operating.accuracy * 100).toFixed(2)}%
                </span>
                <span className="text-[10px] text-cyber-muted block mt-1">
                  retained model utility
                </span>
              </GlassCard>

              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">
                  Utility Cost
                </span>
                <span className="text-3xl font-extrabold text-rose-400">
                  {operating.utility_cost_pp !== null ? `${operating.utility_cost_pp.toFixed(2)} pp` : "0.00 pp"}
                </span>
                <span className="text-[10px] text-cyber-muted block mt-1">
                  accuracy drop vs non-private
                </span>
              </GlassCard>
            </div>
          )}

          {/* Privacy Frontier Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            {/* Epsilon vs Accuracy trade-off */}
            <GlassCard hoverEffect={false}>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">
                Privacy-Utility Frontier
              </h3>
              <p className="text-xs text-cyber-muted mb-4">
                Shows model accuracy scaling as we allocate higher privacy budget bounds (lower epsilon indicates stronger privacy guarantees).
              </p>
              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curveData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="epsilon" type="number" scale="log" domain={["auto", "auto"]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Privacy Budget (Epsilon ε)", position: "insideBottom", offset: -5, fill: "#94a3b8" }} />
                    <YAxis domain={["auto", "auto"]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Accuracy (%)", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0b1020", borderColor: "#172033" }} />
                    <Line type="monotone" dataKey="accuracy" stroke="#06b6d4" strokeWidth={2} activeDot={{ r: 6 }} name="Accuracy" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            {/* Membership Inference attacks */}
            <GlassCard hoverEffect={false}>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono flex items-center space-x-2">
                <Eye className="h-4 w-4 text-cyber-accent" />
                <span>Membership Inference Leakage (Attack AUC)</span>
              </h3>
              <p className="text-xs text-cyber-muted mb-4">
                An attacker attempts to reconstruct if a target URL was in a client's private database. 0.50 denotes pure random guessing (perfect security).
              </p>
              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={attackData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="protocol" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis domain={[0.4, 0.7]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Attack AUC", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0b1020", borderColor: "#172033" }} />
                    <Bar dataKey="auc" fill="#3b82f6" radius={[4, 4, 0, 0]} name="Attack Success Rate">
                      {attackData.map((entry, index) => (
                        <rect
                          key={`rect-${index}`}
                          fill={entry.auc > 0.55 ? "#ef4444" : "#22c55e"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>
          </div>

          {/* Privacy Visual details */}
          <GlassCard className="text-xs space-y-4 text-cyber-muted" hoverEffect={false}>
            <h4 className="text-sm font-bold text-white font-mono uppercase tracking-wider">
              Differential Privacy Noise Mechanism
            </h4>
            <p className="leading-relaxed">
              FedPhish uses a localized Gaussian perturbation system. Before releasing aggregated gradient and hessian histograms to the central server, client devices inject randomized Gaussian noise calibrated by their Renyi Differential Privacy accountant.
            </p>
            <div className="border border-cyber-border/40 p-4 rounded-lg bg-slate-900/40 max-w-md mx-auto text-center font-mono">
              <span className="text-white block font-bold mb-1">CLIENT LOCAL DATA</span>
              <span className="text-cyber-muted block text-[10px] mb-2">never leaves client</span>
              <span className="text-rose-500 block text-xs">❌ Raw URLs</span>
              <span className="text-rose-500 block text-xs mb-2">❌ Model parameters</span>
              <span className="text-emerald-400 block text-xs">➔ Gradient & Hessian Histograms + Gaussian Noise</span>
              <span className="text-white block font-bold mt-2">SERVER GLOBAL AGGREGATION</span>
            </div>
            <p className="leading-relaxed">
              This guarantees that even if the server is compromised or colludes with an attacker, membership reconstruction fails because individual contributions are masked within noise distributions.
            </p>
          </GlassCard>
        </div>
      )}
    </div>
  );
};

export default Privacy;
