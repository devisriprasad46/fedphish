import React, { useState, useEffect } from "react";
import { FlaskConical, Calendar, Clock, Award, ShieldAlert, Cpu, BarChart3, ChevronRight, Activity, ArrowLeft } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Experiments = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedExp, setSelectedExp] = useState(null);
  const [expDetails, setExpDetails] = useState(null);
  const [loadingDetails, setLoadingDetails] = useState(false);

  useEffect(() => {
    const fetchExps = async () => {
      try {
        const res = await api.getExperiments();
        setData(res);
      } catch (err) {
        console.error(err);
      } finally {
        setLoading(false);
      }
    };
    fetchExps();
  }, []);

  const handleSelectExp = async (exp) => {
    setSelectedExp(exp);
    setLoadingDetails(true);
    setExpDetails(null);
    try {
      const res = await api.getExperimentDetails(exp.id);
      setExpDetails(res);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingDetails(false);
    }
  };

  const handleBack = () => {
    setSelectedExp(null);
    setExpDetails(null);
  };

  const getExperimentStatusBadge = (status) => {
    if (status === "available") {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
          COMPLETED
        </span>
      );
    }
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-amber-500/10 text-amber-400 border border-amber-500/20">
        NOT RUN
      </span>
    );
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Detail View */}
      {selectedExp ? (
        <div className="space-y-6">
          <button
            onClick={handleBack}
            className="flex items-center space-x-2 text-xs font-mono text-cyber-accent hover:text-white transition duration-200"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to Experiments Grid</span>
          </button>

          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <h1 className="text-2xl font-extrabold text-white flex items-center space-x-3">
                <FlaskConical className="h-6 w-6 text-cyber-accent glow-accent" />
                <span>{selectedExp.name}</span>
              </h1>
              <p className="text-sm text-cyber-muted mt-1">{selectedExp.description}</p>
            </div>
            {getExperimentStatusBadge(selectedExp.status)}
          </div>

          {loadingDetails ? (
            <GlassCard className="p-12"><SkeletonLoader className="h-48 w-full" /></GlassCard>
          ) : expDetails ? (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
              {/* Left Column: Details & Key Metrics */}
              <div className="lg:col-span-1 space-y-6">
                <GlassCard>
                  <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">
                    Experiment Parameters
                  </h3>
                  <div className="space-y-3 text-xs font-mono text-cyber-muted">
                    {expDetails.seeds && (
                      <div className="flex justify-between">
                        <span>Seeds evaluated:</span>
                        <span className="text-white">{expDetails.seeds.length || expDetails.seeds}</span>
                      </div>
                    )}
                    {expDetails.dirichlet_alphas && (
                      <div className="flex justify-between">
                        <span>Dirichlet Alphas:</span>
                        <span className="text-white">{expDetails.dirichlet_alphas.join(", ")}</span>
                      </div>
                    )}
                    {expDetails.full_accuracy !== undefined && (
                      <div className="flex justify-between">
                        <span>Full Accuracy Reference:</span>
                        <span className="text-white">{(expDetails.full_accuracy * 100).toFixed(2)}%</span>
                      </div>
                    )}
                  </div>
                </GlassCard>

                {/* Interpretation */}
                {expDetails.interpretation && (
                  <GlassCard className="bg-slate-800/10 border-cyber-border/40">
                    <h3 className="text-sm font-bold text-white mb-3 flex items-center space-x-2">
                      <Award className="h-4 w-4 text-cyber-accent animate-pulse" />
                      <span>Key Interpretation</span>
                    </h3>
                    <p className="text-xs text-cyber-muted leading-relaxed">
                      {expDetails.interpretation}
                    </p>
                  </GlassCard>
                )}
              </div>

              {/* Right Column: Detailed JSON Payload / Summary metrics */}
              <div className="lg:col-span-2 space-y-6">
                <GlassCard hoverEffect={false}>
                  <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">
                    JSON Result Output
                  </h3>
                  <pre className="text-[10px] font-mono bg-slate-950 p-4 rounded-lg overflow-auto max-h-96 text-slate-300 border border-cyber-border">
                    {JSON.stringify(expDetails, null, 2)}
                  </pre>
                </GlassCard>
              </div>
            </div>
          ) : (
            <GlassCard className="p-12 text-center text-cyber-muted">
              No detailed results files found for this experiment. Run training first to populate `artifacts/results/`.
            </GlassCard>
          )}
        </div>
      ) : (
        /* Grid View */
        <div className="space-y-8">
          <div className="mb-10 text-center md:text-left">
            <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
              <FlaskConical className="h-8 w-8 text-cyber-accent glow-accent" />
              <span>Experimentation Logs</span>
            </h1>
            <p className="text-cyber-muted text-sm mt-2">
              Browse the seven academic evaluation stages designed to test correctness, parity, non-IID robustness, cost, privacy, and speed.
            </p>
          </div>

          {loading ? (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {Array(6).fill(0).map((_, i) => (
                <GlassCard key={i}><SkeletonLoader className="h-32 w-full" /></GlassCard>
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {data?.experiments?.map((exp) => (
                <GlassCard
                  key={exp.id}
                  onClick={() => handleSelectExp(exp)}
                  className="cursor-pointer hover:border-cyber-accent/40 flex flex-col justify-between"
                >
                  <div>
                    <div className="flex justify-between items-start mb-3">
                      <span className="text-[10px] font-mono text-cyber-muted uppercase tracking-widest">
                        {exp.id.toUpperCase().replace("_", " ")}
                      </span>
                      {getExperimentStatusBadge(exp.status)}
                    </div>
                    <h3 className="text-base font-bold text-white mb-2">{exp.name}</h3>
                    <p className="text-xs text-cyber-muted line-clamp-3">{exp.description}</p>
                  </div>
                  <div className="mt-6 pt-2 border-t border-cyber-border/40 flex justify-between items-center text-xs font-mono text-cyber-accent">
                    <span>View results</span>
                    <ChevronRight className="h-4 w-4" />
                  </div>
                </GlassCard>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default Experiments;
