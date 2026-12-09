import React from "react";
import GlassCard from "./GlassCard";

export const FeatureImportance = ({ contributions = [], extractedFeatures = [] }) => {
  if (!contributions || contributions.length === 0) {
    return (
      <GlassCard className="h-full">
        <h3 className="text-md font-semibold text-white mb-2">Model Explanation</h3>
        <p className="text-sm text-cyber-muted">
          Detailed feature attributions are not calculated or available for this query.
        </p>
      </GlassCard>
    );
  }

  // Find the max contribution to normalize bar widths
  const maxContrib = Math.max(...contributions.map((c) => Math.abs(c.contribution)), 0.01);

  // Map features to their extracted values
  const featureValues = {};
  extractedFeatures.forEach((f) => {
    featureValues[f.name] = f.value;
  });

  return (
    <GlassCard className="h-full">
      <h3 className="text-md font-semibold text-white mb-4">Shapley Feature Contributions</h3>
      <p className="text-xs text-cyber-muted mb-4">
        Top lexical factors contributing to this prediction. Red indicates phishing indicators; green represents legitimate traits.
      </p>

      <div className="space-y-4">
        {contributions.map((c, index) => {
          const isPhishing = c.direction === "phishing";
          const percentage = (Math.abs(c.contribution) / maxContrib) * 100;
          const value = featureValues[c.feature];

          return (
            <div key={index} className="flex flex-col space-y-1">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-slate-300 font-semibold">{c.feature}</span>
                <div className="space-x-2 text-cyber-muted">
                  <span>val: {value !== undefined ? (value === null ? "NaN" : value) : "N/A"}</span>
                  <span className={isPhishing ? "text-rose-400" : "text-emerald-400"}>
                    {isPhishing ? "+" : "-"}
                    {(Math.abs(c.contribution)).toFixed(4)}
                  </span>
                </div>
              </div>

              {/* Progress Bar Container */}
              <div className="w-full h-2 bg-slate-900 rounded-full overflow-hidden flex relative">
                {/* Midline divider */}
                <div className="absolute left-1/2 top-0 bottom-0 w-[1px] bg-slate-700 z-10"></div>
                
                {/* Contribution bar */}
                <div 
                  className={`h-full rounded-full absolute ${
                    isPhishing ? "bg-rose-500 left-1/2" : "bg-emerald-500 right-1/2"
                  }`}
                  style={{
                    width: `${percentage / 2}%`,
                  }}
                ></div>
              </div>
            </div>
          );
        })}
      </div>
    </GlassCard>
  );
};

export default FeatureImportance;
