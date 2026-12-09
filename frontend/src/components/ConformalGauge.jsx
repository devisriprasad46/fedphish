import React from "react";
import { ShieldCheck, ShieldAlert, AlertTriangle } from "lucide-react";

export const ConformalGauge = ({ probability, blockThreshold = 0.9186, allowThreshold = 0.0473, verdict = "SAFE" }) => {
  // Convert probability to angle (0 to 180 degrees)
  const angle = probability * 180 - 90; // -90 deg is left, 90 deg is right

  // Gauge colors based on verdict
  const verdictColors = {
    SAFE: {
      text: "text-emerald-400",
      bg: "bg-emerald-500/10",
      border: "border-emerald-500/20",
      fill: "#22c55e",
      shadow: "shadow-glow-green",
      icon: ShieldCheck,
      desc: "Safe"
    },
    WARN: {
      text: "text-amber-500",
      bg: "bg-amber-500/10",
      border: "border-amber-500/20",
      fill: "#f59e0b",
      shadow: "shadow-glow-yellow",
      icon: AlertTriangle,
      desc: "Suspicious"
    },
    PHISHING: {
      text: "text-rose-500",
      bg: "bg-rose-500/10",
      border: "border-rose-500/20",
      fill: "#ef4444",
      shadow: "shadow-glow-red",
      icon: ShieldAlert,
      desc: "Phishing"
    }
  };

  const currentStyle = verdictColors[verdict] || verdictColors.WARN;
  const VerdictIcon = currentStyle.icon;

  // Arc path calculation helpers
  const polarToCartesian = (centerX, centerY, radius, angleInDegrees) => {
    const angleInRadians = ((angleInDegrees - 90) * Math.PI) / 180.0;
    return {
      x: centerX + radius * Math.cos(angleInRadians),
      y: centerY + radius * Math.sin(angleInRadians)
    };
  };

  const describeArc = (x, y, radius, startAngle, endAngle) => {
    const start = polarToCartesian(x, y, radius, endAngle);
    const end = polarToCartesian(x, y, radius, startAngle);
    const largeArcFlag = endAngle - startAngle <= 180 ? "0" : "1";
    return [
      "M", start.x, start.y,
      "A", radius, radius, 0, largeArcFlag, 0, end.x, end.y
    ].join(" ");
  };

  // Convert thresholds to angles
  const allowAngle = allowThreshold * 180;
  const blockAngle = blockThreshold * 180;

  return (
    <div className="flex flex-col items-center justify-center p-4">
      {/* Gauge SVG */}
      <div className="relative w-64 h-36">
        <svg viewBox="0 0 200 120" className="w-full h-full">
          {/* Defs for gradients */}
          <defs>
            <linearGradient id="gauge-grad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#10b981" />
              <stop offset="50%" stopColor="#f59e0b" />
              <stop offset="100%" stopColor="#ef4444" />
            </linearGradient>
          </defs>

          {/* Background Arc */}
          <path
            d={describeArc(100, 100, 80, -90, 90)}
            fill="none"
            stroke="#1e293b"
            strokeWidth="12"
            strokeLinecap="round"
          />

          {/* Calibrated Bands */}
          {/* Safe Band */}
          <path
            d={describeArc(100, 100, 80, -90, -90 + allowAngle)}
            fill="none"
            stroke="#10b981"
            strokeWidth="14"
            opacity="0.35"
          />

          {/* Warn Band */}
          <path
            d={describeArc(100, 100, 80, -90 + allowAngle, -90 + blockAngle)}
            fill="none"
            stroke="#f59e0b"
            strokeWidth="14"
            opacity="0.35"
          />

          {/* Block Band */}
          <path
            d={describeArc(100, 100, 80, -90 + blockAngle, 90)}
            fill="none"
            stroke="#ef4444"
            strokeWidth="14"
            opacity="0.35"
          />

          {/* Active Probability Fill (Arc up to probability) */}
          <path
            d={describeArc(100, 100, 80, -90, -90 + (probability * 180))}
            fill="none"
            stroke="url(#gauge-grad)"
            strokeWidth="12"
            strokeLinecap="round"
          />

          {/* Allow & Block Threshold Ticks */}
          {/* Allow tick */}
          {(() => {
            const pos = polarToCartesian(100, 100, 80, allowAngle - 90);
            return (
              <circle cx={pos.x} cy={pos.y} r="3" fill="#ffffff" />
            );
          })()}

          {/* Block tick */}
          {(() => {
            const pos = polarToCartesian(100, 100, 80, blockAngle - 90);
            return (
              <circle cx={pos.x} cy={pos.y} r="3" fill="#ffffff" />
            );
          })()}

          {/* Needle Indicator */}
          {(() => {
            const needleLen = 70;
            const needleTip = polarToCartesian(100, 100, needleLen, probability * 180 - 90);
            return (
              <g>
                <line
                  x1="100"
                  y1="100"
                  x2={needleTip.x}
                  y2={needleTip.y}
                  stroke={currentStyle.fill}
                  strokeWidth="3"
                  strokeLinecap="round"
                />
                <circle cx="100" cy="100" r="6" fill="#1e293b" stroke={currentStyle.fill} strokeWidth="2" />
              </g>
            );
          })()}
        </svg>

        {/* Floating Value */}
        <div className="absolute inset-x-0 bottom-0 flex flex-col items-center">
          <span className="text-3xl font-extrabold text-white tracking-tight">
            {(probability * 100).toFixed(2)}%
          </span>
          <span className="text-xs text-cyber-muted uppercase tracking-wider mt-1">
            calibrated score
          </span>
        </div>
      </div>

      {/* Verdict Label */}
      <div className={`mt-6 flex items-center space-x-2 px-5 py-2.5 rounded-full border ${currentStyle.bg} ${currentStyle.border} ${currentStyle.shadow} transition-all duration-300`}>
        <VerdictIcon className={`h-5 w-5 ${currentStyle.text} animate-pulse`} />
        <span className={`text-sm font-bold uppercase tracking-wider ${currentStyle.text}`}>
          {currentStyle.desc}: {verdict}
        </span>
      </div>
    </div>
  );
};

export default ConformalGauge;
