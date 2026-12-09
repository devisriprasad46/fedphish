import React from "react";
import { BookOpen, ShieldAlert, Cpu, Eye, Award, CheckCircle2, HelpCircle } from "lucide-react";
import GlassCard from "../components/GlassCard";

export const Research = () => {
  const sections = [
    {
      title: "Problem & Motivation",
      icon: ShieldAlert,
      color: "text-rose-400",
      bg: "bg-rose-500/10",
      border: "border-rose-500/20",
      content:
        "phishing filters must process millions of private clicks. Uploading raw URLs to a centralized server exposes complete, time-stamped browser histories, violating user privacy. Conversely, training local models independently inside client silos misses valuable threat signals from other organizations.",
    },
    {
      title: "Federated Histogram GBDT",
      icon: BookOpen,
      color: "text-blue-400",
      bg: "bg-blue-500/10",
      border: "border-blue-500/20",
      content:
        "FedPhish implements federated GBDT training using binned histograms. Rather than sharing raw records, clients compute local gradients and hessians, binning them into histograms. The server aggregates these sums, deriving split criteria that achieve exact mathematical equivalence to centralized pooling without leakage.",
    },
    {
      title: "Differential Privacy Bounds",
      icon: Eye,
      color: "text-indigo-400",
      bg: "bg-indigo-500/10",
      border: "border-indigo-500/20",
      content:
        "We inject Gaussian noise into aggregated histograms to guarantee formal Differential Privacy. Using Renyi Differential Privacy (RDP) accounting, we bound information leakage (epsilon ε, delta δ), protecting clients against membership inference attacks and data reconstruction threats.",
    },
    {
      title: "Conformal False-Positive Control",
      icon: Award,
      color: "text-emerald-400",
      bg: "bg-emerald-500/10",
      border: "border-emerald-500/20",
      content:
        "Standard classifiers use arbitrary 0.5 probability thresholds, leading to high false-positives that disrupt normal user traffic. FedPhish uses conformal calibration on a held-out split to select strict thresholds, bounding the False Positive Rate (FPR) strictly at α = 1%, with a calibrated warning band for ambiguous cases.",
    },
    {
      title: "Deployment Tiers",
      icon: Cpu,
      color: "text-cyan-400",
      bg: "bg-cyan-500/10",
      border: "border-cyan-500/20",
      content:
        "We structure features into acquisition cost tiers. Tier-0 uses only lexical URL metrics, enabling offline browser-ready extensions (latency < 40ms). Tiers 1 & 2 query page contents and WHOIS details. We evaluate this frontier to match accuracy against latency limits.",
    },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-12 text-center md:text-left">
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <BookOpen className="h-8 w-8 text-cyber-accent glow-accent" />
          <span>Research Presentation & Methodology</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2">
          FedPhish: Communication-efficient, privacy-preserving collaborative gradient boosting for web security.
        </p>
      </div>

      {/* Grid of Sections */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mb-12">
        {sections.map((sec, index) => {
          const Icon = sec.icon;
          return (
            <GlassCard key={index} className="flex flex-col justify-between" hoverEffect={true}>
              <div>
                <div className="flex items-center space-x-3 mb-4">
                  <div className={`p-2.5 rounded-lg border ${sec.bg} ${sec.border}`}>
                    <Icon className={`h-5 w-5 ${sec.color}`} />
                  </div>
                  <h3 className="text-lg font-bold text-white">{sec.title}</h3>
                </div>
                <p className="text-sm text-cyber-muted leading-relaxed font-light">
                  {sec.content}
                </p>
              </div>
            </GlassCard>
          );
        })}

        {/* Contributions Summary Card */}
        <GlassCard className="md:col-span-2 bg-gradient-to-r from-blue-500/5 to-cyan-500/5 border-cyber-accent/20">
          <div className="flex items-center space-x-3 mb-6">
            <div className="p-2.5 rounded-lg border border-cyber-accent/20 bg-cyber-accent/10">
              <Award className="h-6 w-6 text-cyber-accent animate-pulse" />
            </div>
            <h3 className="text-xl font-bold text-white">Academic & Practical Contributions</h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs text-cyber-muted">
            <div className="space-y-2">
              <div className="flex items-center space-x-2 text-white font-bold font-mono">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                <span>1. Mathematically Equivalent</span>
              </div>
              <p className="font-light leading-relaxed">
                Histograms are aggregated additively at the server. This retains the exact GBDT trees as centralized pooling, costing communication rather than accuracy.
              </p>
            </div>

            <div className="space-y-2">
              <div className="flex items-center space-x-2 text-white font-bold font-mono">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                <span>2. Formal DP Guarantees</span>
              </div>
              <p className="font-light leading-relaxed">
                Injecting calibrated Gaussian noise into GBDT histogram aggregation allows formal differential privacy protection without weight leakage.
              </p>
            </div>

            <div className="space-y-2">
              <div className="flex items-center space-x-2 text-white font-bold font-mono">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                <span>3. Live Extension Deployability</span>
              </div>
              <p className="font-light leading-relaxed">
                Evaluating feature tiers isolates Tier-0, ensuring that browser agents run lexical analysis immediately under 40ms without sending active network lookups.
              </p>
            </div>
          </div>
        </GlassCard>
      </div>
    </div>
  );
};

export default Research;
