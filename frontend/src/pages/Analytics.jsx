import React, { useState, useEffect } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { LineChart as ChartIcon, Table, Grid, BarChart3, AlertCircle, RefreshCw } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Analytics = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedConfModel, setSelectedConfModel] = useState("FedHistGBDT (ours)");

  const fetchAnalytics = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAnalytics();
      setData(res);
      // Set default confusion matrix model if available
      if (res?.exp01_main?.confusion_matrices) {
        const models = Object.keys(res.exp01_main.confusion_matrices);
        const ours = models.find(m => m.toLowerCase().includes("ours"));
        if (ours) setSelectedConfModel(ours);
      }
    } catch (err) {
      console.error(err);
      setError("Failed to fetch analytics datasets. Please verify the backend service.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAnalytics();
  }, []);

  // Helper to downsample arrays for Recharts rendering (max ~30 points)
  const getDownsampledROC = () => {
    if (!data?.exp01_main?.roc_curve) return [];
    const { fpr, tpr } = data.exp01_main.roc_curve;
    const len = fpr.length;
    const step = Math.max(Math.floor(len / 30), 1);
    const result = [];
    for (let i = 0; i < len; i += step) {
      result.push({
        fpr: parseFloat(fpr[i].toFixed(4)),
        tpr: parseFloat(tpr[i].toFixed(4)),
      });
    }
    // Ensure final point (1.0, 1.0) is included
    if (result[result.length - 1].fpr !== 1) {
      result.push({ fpr: 1, tpr: 1 });
    }
    return result;
  };

  const getDownsampledPR = () => {
    if (!data?.exp01_main?.pr_curve) return [];
    const { precision, recall } = data.exp01_main.pr_curve;
    const len = precision.length;
    const step = Math.max(Math.floor(len / 30), 1);
    const result = [];
    for (let i = 0; i < len; i += step) {
      result.push({
        recall: parseFloat(recall[i].toFixed(4)),
        precision: parseFloat(precision[i].toFixed(4)),
      });
    }
    return result;
  };

  const getOursPerformance = () => {
    if (!data?.exp01_main?.aggregated) return null;
    return data.exp01_main.aggregated.find(r => r.model.toLowerCase().includes("ours")) || data.exp01_main.aggregated[0];
  };

  const getSortedBaselines = () => {
    if (!data?.exp01_main?.aggregated) return [];
    return [...data.exp01_main.aggregated].sort((a, b) => b.accuracy_mean - a.accuracy_mean);
  };

  const getConfusionMatrix = () => {
    if (!data?.exp01_main?.confusion_matrices) return null;
    const matrix = data.exp01_main.confusion_matrices[selectedConfModel];
    if (!matrix) return null;
    const [tn, fp, fn, tp] = matrix;
    return { tn, fp, fn, tp };
  };

  const rocData = getDownsampledROC();
  const prData = getDownsampledPR();
  const oursPerf = getOursPerformance();
  const baselines = getSortedBaselines();
  const confMatrix = getConfusionMatrix();

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-10 text-center md:text-left">
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <ChartIcon className="h-8 w-8 text-cyber-accent glow-accent" />
          <span>Analytics & Model Performance</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2">
          Compare FedHistGBDT against centralized and decentralized baseline architectures evaluated across independent randomized seeds.
        </p>
      </div>

      {error && (
        <GlassCard className="border-rose-500/30 bg-rose-500/5 flex flex-col items-center justify-center text-center p-12 mb-8">
          <AlertCircle className="h-12 w-12 text-rose-500 mb-4" />
          <h3 className="text-lg font-bold text-white mb-2">Failed to Load Analytics</h3>
          <p className="text-sm text-cyber-muted max-w-md mb-6">{error}</p>
          <button
            onClick={fetchAnalytics}
            className="px-5 py-2.5 border border-rose-500/50 text-rose-400 hover:bg-rose-500 hover:text-white rounded-md flex items-center space-x-2 transition duration-200"
          >
            <RefreshCw className="h-4 w-4" />
            <span>Retry Loading</span>
          </button>
        </GlassCard>
      )}

      {loading && !error && (
        <div className="space-y-8">
          <div className="grid grid-cols-1 md:grid-cols-5 gap-6">
            {Array(5).fill(0).map((_, i) => (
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
          {/* Key Metrics Row */}
          {oursPerf && (
            <div className="grid grid-cols-1 md:grid-cols-5 gap-6">
              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">Accuracy</span>
                <span className="text-3xl font-extrabold text-white">{(oursPerf.accuracy_mean * 100).toFixed(2)}%</span>
                <span className="text-[10px] text-cyber-muted block mt-1">±{(oursPerf.accuracy_std * 100).toFixed(2)} pp</span>
              </GlassCard>
              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">ROC-AUC</span>
                <span className="text-3xl font-extrabold text-white">{oursPerf.roc_auc_mean.toFixed(4)}</span>
                <span className="text-[10px] text-cyber-muted block mt-1">Area Under Curve</span>
              </GlassCard>
              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">F1 Score</span>
                <span className="text-3xl font-extrabold text-white">{oursPerf.f1_mean.toFixed(4)}</span>
                <span className="text-[10px] text-cyber-muted block mt-1">Harmonic Mean</span>
              </GlassCard>
              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">TPR @ 1% FPR</span>
                <span className="text-3xl font-extrabold text-white">{oursPerf["tpr_at_fpr_0.01_mean"].toFixed(4)}</span>
                <span className="text-[10px] text-cyber-muted block mt-1">Safe Operating Point</span>
              </GlassCard>
              <GlassCard>
                <span className="text-xs font-mono text-cyber-muted block uppercase tracking-wider mb-1">Calibration ECE</span>
                <span className="text-3xl font-extrabold text-white">{oursPerf.ece_mean.toFixed(4)}</span>
                <span className="text-[10px] text-cyber-muted block mt-1">Lower is better</span>
              </GlassCard>
            </div>
          )}

          {/* Interactive Recharts Plots */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            {/* ROC Curve */}
            <GlassCard>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">ROC Curve Comparison</h3>
              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rocData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "False Positive Rate (FPR)", position: "insideBottom", offset: -5, fill: "#94a3b8" }} />
                    <YAxis type="number" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "True Positive Rate (TPR)", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0b1020", borderColor: "#172033" }} labelFormatter={(val) => `FPR: ${val}`} />
                    <Line type="monotone" dataKey="tpr" stroke="#3b82f6" strokeWidth={2.5} dot={false} name="FedHistGBDT (Ours)" />
                    {/* diagonal reference line */}
                    <Line data={[{fpr:0, tpr:0}, {fpr:1, tpr:1}]} type="monotone" dataKey="tpr" stroke="#64748b" strokeWidth={1} strokeDasharray="5 5" dot={false} name="Random guessing" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            {/* Precision Recall Curve */}
            <GlassCard>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">Precision-Recall Curve</h3>
              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={prData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="recall" type="number" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Recall", position: "insideBottom", offset: -5, fill: "#94a3b8" }} />
                    <YAxis type="number" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: "Precision", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0b1020", borderColor: "#172033" }} labelFormatter={(val) => `Recall: ${val}`} />
                    <Line type="monotone" dataKey="precision" stroke="#06b6d4" strokeWidth={2.5} dot={false} name="PR Curve" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>
          </div>

          {/* Model Comparisons & Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
            {/* Table of all models */}
            <GlassCard className="lg:col-span-2 overflow-x-auto" hoverEffect={false}>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono flex items-center space-x-2">
                <Table className="h-4 w-4 text-cyber-accent" />
                <span>Benchmark Comparison Matrix</span>
              </h3>
              
              <table className="min-w-full text-xs font-mono text-left">
                <thead>
                  <tr className="border-b border-cyber-border text-cyber-muted">
                    <th className="py-3 px-2">Model Architecture</th>
                    <th className="py-3 px-2 text-right">Accuracy</th>
                    <th className="py-3 px-2 text-right">F1</th>
                    <th className="py-3 px-2 text-right">ROC-AUC</th>
                    <th className="py-3 px-2 text-right">TPR@1%FPR</th>
                    <th className="py-3 px-2 text-right">ECE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-cyber-border/40">
                  {baselines.map((row, index) => {
                    const isOurs = row.model.toLowerCase().includes("ours");
                    return (
                      <tr key={index} className={`hover:bg-slate-800/20 ${isOurs ? "bg-blue-500/5 text-cyber-accent font-bold" : "text-slate-300"}`}>
                        <td className="py-3 px-2">{row.model}</td>
                        <td className="py-3 px-2 text-right">{(row.accuracy_mean * 100).toFixed(2)}%</td>
                        <td className="py-3 px-2 text-right">{row.f1_mean.toFixed(4)}</td>
                        <td className="py-3 px-2 text-right">{row.roc_auc_mean.toFixed(4)}</td>
                        <td className="py-3 px-2 text-right">{row["tpr_at_fpr_0.01_mean"].toFixed(4)}</td>
                        <td className="py-3 px-2 text-right">{row.ece_mean.toFixed(4)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </GlassCard>

            {/* Interactive Confusion Matrix */}
            <GlassCard className="lg:col-span-1" hoverEffect={false}>
              <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono flex items-center space-x-2">
                <Grid className="h-4 w-4 text-cyber-accent" />
                <span>Confusion Matrix</span>
              </h3>

              <div className="mb-4">
                <label className="block text-[10px] uppercase text-cyber-muted font-mono tracking-wider mb-2">
                  Select Model
                </label>
                <select
                  value={selectedConfModel}
                  onChange={(e) => setSelectedConfModel(e.target.value)}
                  className="w-full bg-slate-900 border border-cyber-border rounded-md px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-cyber-accent"
                >
                  {Object.keys(data.exp01_main.confusion_matrices).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              {confMatrix && (
                <div className="grid grid-cols-2 gap-2 text-center font-mono text-xs text-white">
                  {/* TN */}
                  <div className="bg-slate-900/60 p-4 border border-cyber-border/40 rounded-md">
                    <span className="text-[10px] text-cyber-muted block">True Negative (TN)</span>
                    <span className="text-lg font-bold text-emerald-400">{confMatrix.tn.toLocaleString()}</span>
                  </div>
                  {/* FP */}
                  <div className="bg-rose-500/5 p-4 border border-rose-500/20 rounded-md">
                    <span className="text-[10px] text-cyber-muted block">False Positive (FP)</span>
                    <span className="text-lg font-bold text-rose-400">{confMatrix.fp.toLocaleString()}</span>
                  </div>
                  {/* FN */}
                  <div className="bg-rose-500/5 p-4 border border-rose-500/20 rounded-md">
                    <span className="text-[10px] text-cyber-muted block">False Negative (FN)</span>
                    <span className="text-lg font-bold text-rose-400">{confMatrix.fn.toLocaleString()}</span>
                  </div>
                  {/* TP */}
                  <div className="bg-slate-900/60 p-4 border border-cyber-border/40 rounded-md">
                    <span className="text-[10px] text-cyber-muted block">True Positive (TP)</span>
                    <span className="text-lg font-bold text-emerald-400">{confMatrix.tp.toLocaleString()}</span>
                  </div>
                </div>
              )}

              <p className="text-[10px] text-cyber-muted mt-4 leading-relaxed">
                Confusion grid evaluated on test split partition sizes containing exactly {confMatrix ? (confMatrix.tn + confMatrix.fp + confMatrix.fn + confMatrix.tp).toLocaleString() : "11,480"} sample rows.
              </p>
            </GlassCard>
          </div>
        </div>
      )}
    </div>
  );
};

export default Analytics;
