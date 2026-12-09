import React from "react";

export const GlassCard = ({ children, className = "", hoverEffect = true }) => {
  return (
    <div
      className={`glass-panel rounded-xl p-6 ${
        hoverEffect ? "glass-panel-hover" : ""
      } ${className}`}
    >
      {children}
    </div>
  );
};

export default GlassCard;
