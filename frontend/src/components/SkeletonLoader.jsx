import React from "react";

export const SkeletonLoader = ({ className = "" }) => {
  return (
    <div className={`animate-pulse bg-slate-800 rounded ${className}`}></div>
  );
};

export default SkeletonLoader;
