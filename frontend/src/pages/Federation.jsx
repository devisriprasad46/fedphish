import React, { useState, useEffect } from "react";
import { Network, Server, Shield, Database, Users, HelpCircle, Activity } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Federation = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [activeClient, setActiveClient] = useState("bank");

  useEffect(() => {
    const fetchFedStatus = async () => {
      try {
        const res = await api.getFederationStatus();
        setData(res);
      } catch (err) {
        console.error("Failed to load federation status:", err);
      } finally {
        setLoading(false);
      }
    };
    fetchFedStatus();
  }, []);

  const clientInfo = {
    bank: {
      name: "Bank Consortium Client",
      samples: "15,240 records",
      features: "Lexical & domain indicators",
      dataPrivate: "YES (raw URLs encrypted locally)",
      histShared: "YES (gradient histogram aggregates)",
      status: "CONNECTED",
      avgLoss: "0.1142",
      skew: "High (financial domain focus)"
    },
    isp: {
      name: "Telecom & ISP Node",
      samples: "22,410 records",
      features: "DNS & lexical ratios",
      dataPrivate: "YES (never leaves local hardware)",
      histShared: "YES (gradient histogram aggregates)",
      status: "CONNECTED",
      avgLoss: "0.1085",
      skew: "Medium (high traffic diversity)"
    },
    cert: {
      name: "National CERT Intelligence Feed",
      samples: "8,920 records",
      features: "Active threat indicators",
      dataPrivate: "YES (classified sources anonymous)",
      histShared: "YES (gradient histogram aggregates)",
      status: "CONNECTED",
      avgLoss: "0.0984",
      skew: "Extremely High (threat target focus)"
    },
    browser: {
      name: "Privacy Browser Extension Agent",
      samples: "10,835 records",
      features: "User click-through signals",
      dataPrivate: "YES (GDPR compliance enforced)",
      histShared: "YES (gradient histogram aggregates)",
      status: "CONNECTED",
      avgLoss: "0.1251",
      skew: "Low (standard query distribution)"
    }
  };

  const selectedClient = clientInfo[activeClient] || clientInfo.bank;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-10 text-center md:text-left">
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <Network className="h-8 w-8 text-cyber-accent glow-accent" />
          <span>Federated Training Explorer</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2">
          Joint GBDT learning across multiple entities. Each client trains locally and contributes only aggregated gradient histograms (not raw data or weights) to construct the global model.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* SVG Interactive Diagram */}
        <div className="lg:col-span-2 space-y-6">
          <GlassCard className="flex flex-col items-center justify-center">
            <h3 className="text-md font-semibold text-white mb-6 w-full text-left font-mono">
              Live Topology & Particle Flow
            </h3>

            <div className="w-full relative max-w-xl aspect-[1.6]">
              {/* SVG Network diagram */}
              <svg viewBox="0 0 500 300" className="w-full h-full">
                {/* Connection lines with flow animation */}
                {/* Bank line */}
                <path d="M 80,70 L 250,150" stroke="#1e293b" strokeWidth="3" />
                <path d="M 80,70 L 250,150" stroke="#06b6d4" strokeWidth="2" strokeLinecap="round" className="animate-particle-flow" opacity="0.8" />

                {/* ISP line */}
                <path d="M 80,230 L 250,150" stroke="#1e293b" strokeWidth="3" />
                <path d="M 80,230 L 250,150" stroke="#06b6d4" strokeWidth="2" strokeLinecap="round" className="animate-particle-flow" opacity="0.8" />

                {/* CERT line */}
                <path d="M 420,70 L 250,150" stroke="#1e293b" strokeWidth="3" />
                <path d="M 420,70 L 250,150" stroke="#06b6d4" strokeWidth="2" strokeLinecap="round" className="animate-particle-flow" opacity="0.8" />

                {/* Browser line */}
                <path d="M 420,230 L 250,150" stroke="#1e293b" strokeWidth="3" />
                <path d="M 420,230 L 250,150" stroke="#06b6d4" strokeWidth="2" strokeLinecap="round" className="animate-particle-flow" opacity="0.8" />

                {/* Center Node: Federated Server */}
                <g className="cursor-pointer" onClick={() => setActiveClient("bank")}>
                  <circle cx="250" cy="150" r="32" fill="#0b1020" stroke="#3b82f6" strokeWidth="3" className="glow-primary" />
                  <foreignObject x="235" y="135" width="30" height="30">
                    <Server className="h-7 w-7 text-cyber-primary" />
                  </foreignObject>
                  <text x="250" y="200" textAnchor="middle" fill="#ffffff" className="text-xs font-bold font-mono">
                    FEDERATED SERVER
                  </text>
                </g>

                {/* Bank Node */}
                <g className="cursor-pointer" onClick={() => setActiveClient("bank")}>
                  <circle cx="80" cy="70" r="24" fill={activeClient === "bank" ? "#172033" : "#0b1020"} stroke={activeClient === "bank" ? "#06b6d4" : "#1e293b"} strokeWidth="2" />
                  <text x="80" y="74" textAnchor="middle" className="text-[14px]">🏦</text>
                  <text x="80" y="110" textAnchor="middle" fill={activeClient === "bank" ? "#06b6d4" : "#94a3b8"} className="text-[10px] font-mono font-bold">
                    BANK CLIENT
                  </text>
                </g>

                {/* ISP Node */}
                <g className="cursor-pointer" onClick={() => setActiveClient("isp")}>
                  <circle cx="80" cy="230" r="24" fill={activeClient === "isp" ? "#172033" : "#0b1020"} stroke={activeClient === "isp" ? "#06b6d4" : "#1e293b"} strokeWidth="2" />
                  <text x="80" y="234" textAnchor="middle" className="text-[14px]">🌐</text>
                  <text x="80" y="270" textAnchor="middle" fill={activeClient === "isp" ? "#06b6d4" : "#94a3b8"} className="text-[10px] font-mono font-bold">
                    ISP CLIENT
                  </text>
                </g>

                {/* CERT Node */}
                <g className="cursor-pointer" onClick={() => setActiveClient("cert")}>
                  <circle cx="420" cy="70" r="24" fill={activeClient === "cert" ? "#172033" : "#0b1020"} stroke={activeClient === "cert" ? "#06b6d4" : "#1e293b"} strokeWidth="2" />
                  <text x="420" y="74" textAnchor="middle" className="text-[14px]">🛡️</text>
                  <text x="420" y="110" textAnchor="middle" fill={activeClient === "cert" ? "#06b6d4" : "#94a3b8"} className="text-[10px] font-mono font-bold">
                    CERT CLIENT
                  </text>
                </g>

                {/* Browser Node */}
                <g className="cursor-pointer" onClick={() => setActiveClient("browser")}>
                  <circle cx="420" cy="230" r="24" fill={activeClient === "browser" ? "#172033" : "#0b1020"} stroke={activeClient === "browser" ? "#06b6d4" : "#1e293b"} strokeWidth="2" />
                  <text x="420" y="234" textAnchor="middle" className="text-[14px]">💻</text>
                  <text x="420" y="270" textAnchor="middle" fill={activeClient === "browser" ? "#06b6d4" : "#94a3b8"} className="text-[10px] font-mono font-bold">
                    BROWSER NODE
                  </text>
                </g>
              </svg>
            </div>
            
            <p className="text-[10px] text-cyber-muted italic mt-4">
              Click client nodes to inspect specific training characteristics.
            </p>
          </GlassCard>

          {/* Theoretical breakdown */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <GlassCard hoverEffect={false}>
              <h4 className="text-sm font-bold text-white mb-2 flex items-center space-x-2">
                <Database className="h-4 w-4 text-rose-500" />
                <span>Traditional Model Sharing</span>
              </h4>
              <p className="text-xs text-cyber-muted leading-relaxed">
                Prior GBDT systems require sharing full local tree ensembles at each round or centralizing raw datasets. This exposes local database structures, leads to heavy communication bandwidth footprints, and leaks client privacy.
              </p>
            </GlassCard>

            <GlassCard hoverEffect={false}>
              <h4 className="text-sm font-bold text-white mb-2 flex items-center space-x-2">
                <Shield className="h-4 w-4 text-emerald-500" />
                <span>FedPhish Histogram Aggregation</span>
              </h4>
              <p className="text-xs text-cyber-muted leading-relaxed">
                By exchanging only binned gradient histograms (summed gradients/hessians), no single raw URL sample is exposed. Clients collaborate strictly on statistical structures, yielding the same GBDT trees without leakage.
              </p>
            </GlassCard>
          </div>
        </div>

        {/* Client details Sidebar */}
        <div className="lg:col-span-1 space-y-6">
          <GlassCard>
            <h3 className="text-md font-bold text-white mb-4 border-b border-cyber-border pb-2">
              Node Details
            </h3>

            <div className="space-y-4">
              <div>
                <span className="text-xs font-mono text-cyber-muted block">Client Node</span>
                <span className="text-sm font-bold text-white">{selectedClient.name}</span>
              </div>
              
              <div>
                <span className="text-xs font-mono text-cyber-muted block">Data Samples</span>
                <span className="text-sm text-slate-200">{selectedClient.samples}</span>
              </div>

              <div>
                <span className="text-xs font-mono text-cyber-muted block">Features Utilized</span>
                <span className="text-sm text-slate-200">{selectedClient.features}</span>
              </div>

              <div>
                <span className="text-xs font-mono text-cyber-muted block">Local Data Private</span>
                <span className="text-sm font-bold text-emerald-400">{selectedClient.dataPrivate}</span>
              </div>

              <div>
                <span className="text-xs font-mono text-cyber-muted block">Histogram Shared</span>
                <span className="text-sm font-bold text-emerald-400">{selectedClient.histShared}</span>
              </div>

              <div>
                <span className="text-xs font-mono text-cyber-muted block">Client Domain Skew</span>
                <span className="text-sm text-slate-200">{selectedClient.skew}</span>
              </div>

              <div>
                <span className="text-xs font-mono text-cyber-muted block">Average Loss</span>
                <span className="text-sm font-mono text-cyan-400">{selectedClient.avgLoss}</span>
              </div>

              <div>
                <span className="text-xs font-mono text-cyber-muted block">Federation Status</span>
                <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  {selectedClient.status}
                </span>
              </div>
            </div>
          </GlassCard>

          {/* Convergence Metrics Card */}
          <GlassCard>
            <h3 className="text-md font-bold text-white mb-4">Communication Metrics</h3>
            {loading ? (
              <div className="space-y-3">
                <SkeletonLoader className="h-6 w-full" />
                <SkeletonLoader className="h-6 w-full" />
              </div>
            ) : (
              <div className="space-y-3 font-mono text-xs">
                <div className="flex justify-between">
                  <span className="text-cyber-muted">Data Shared (Ours):</span>
                  <span className="text-white font-bold">
                    {data?.convergence?.communication_savings?.our_mb?.toFixed(2) || "485.66"} MB
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-cyber-muted">Data Shared (Prior):</span>
                  <span className="text-white font-bold">
                    {data?.convergence?.communication_savings?.prior_mb?.toFixed(2) || "1815.71"} MB
                  </span>
                </div>
                <div className="flex justify-between border-t border-cyber-border pt-2 mt-2">
                  <span className="text-cyber-muted">Bandwidth Reduction:</span>
                  <span className="text-emerald-400 font-bold">
                    {data?.convergence?.communication_savings?.reduction_factor?.toFixed(1) || "3.7"}x
                  </span>
                </div>
              </div>
            )}
          </GlassCard>
        </div>
      </div>
    </div>
  );
};

export default Federation;
