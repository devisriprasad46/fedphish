import React, { useState, useEffect } from "react";
import { useSearchParams } from "react-router-dom";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip as ChartTooltip, Legend as ChartLegend } from "recharts";
import { Shield, ShieldAlert, ShieldCheck, Play, ArrowRight, Loader2, AlertCircle, RefreshCw, Upload, FileSpreadsheet, Search, ChevronLeft, ChevronRight } from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import ConformalGauge from "../components/ConformalGauge";
import FeatureImportance from "../components/FeatureImportance";

export const Detect = () => {
  const [searchParams] = useSearchParams();
  const [activeTab, setActiveTab] = useState(() => {
    try {
      const tab = new URLSearchParams(window.location.search).get("tab");
      return (tab === "csv" || tab === "batch") ? "csv" : "single";
    } catch {
      return "single";
    }
  });

  // --------------------------------------------------------------------------
  // Tab 1: Single URL Scan State & Handlers
  // --------------------------------------------------------------------------
  const [url, setUrl] = useState("");
  const [singleLoading, setSingleLoading] = useState(false);
  const [scanStep, setScanStep] = useState(0);
  const [singleResult, setSingleResult] = useState(null);
  const [singleError, setSingleError] = useState(null);

  // Sync with URL query parameters (e.g. from Dataset page clicks)
  useEffect(() => {
    const paramUrl = searchParams.get("url");
    const paramTab = searchParams.get("tab");
    if (paramTab === "csv" || paramTab === "batch") {
      setActiveTab("csv");
    } else if (paramUrl) {
      setUrl(paramUrl);
      setActiveTab("single");
      setSingleResult(null);
      setSingleError(null);
    }
  }, [searchParams]);

  const examples = [
    { label: "Legitimate - Google Portal", value: "http://www.google.com" },
    { label: "Legitimate - BBC News", value: "http://www.bbc.com" },
    { label: "Suspicious - IP Address Host", value: "http://192.168.44.201/secure/login.php?account=verify" },
    { label: "Suspicious - Brand in Subdomain", value: "http://paypal.com.security-check-login.tk/webscr?cmd=_login" },
    { label: "Suspicious - Long Apple ID Obfuscation", value: "http://secure-appleid.apple.com.verify-account-information-update.xyz/login/signin/index.php?session=a83jd7" },
  ];

  const handleSelectExample = (e) => {
    setUrl(e.target.value);
    setSingleResult(null);
    setSingleError(null);
  };

  const runScanningAnimation = () => {
    return new Promise((resolve) => {
      setScanStep(1); // Parsing URL
      setTimeout(() => {
        setScanStep(2); // Extracting lexical features
        setTimeout(() => {
          setScanStep(3); // Running GBDT trees
          setTimeout(() => {
            setScanStep(4); // Computing conformal bounds
            setTimeout(() => {
              resolve();
            }, 300);
          }, 350);
        }, 350);
      }, 300);
    });
  };

  const handleSingleAnalyze = async (e) => {
    e.preventDefault();
    if (!url.trim()) return;

    setSingleLoading(true);
    setSingleResult(null);
    setSingleError(null);
    setScanStep(0);

    try {
      const [apiResponse] = await Promise.all([
        api.detectUrl(url),
        runScanningAnimation()
      ]);
      setSingleResult(apiResponse);
    } catch (err) {
      console.error(err);
      setSingleError(
        err.response?.data?.detail || 
        "FedPhish single detection service is currently offline. Please ensure the backend is running."
      );
    } finally {
      setSingleLoading(false);
      setScanStep(0);
    }
  };

  // --------------------------------------------------------------------------
  // Tab 2: Batch CSV Upload State & Handlers
  // --------------------------------------------------------------------------
  const [selectedFile, setSelectedFile] = useState(null);
  const [csvLoading, setCsvLoading] = useState(false);
  const [csvResult, setCsvResult] = useState(null);
  const [csvError, setCsvError] = useState(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [verdictFilter, setVerdictFilter] = useState("ALL");
  const [currentPage, setCurrentPage] = useState(1);
  const pageSize = 15;

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
      setCsvResult(null);
      setCsvError(null);
      setCurrentPage(1);
    }
  };

  const handleCsvUpload = async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    setCsvLoading(true);
    setCsvResult(null);
    setCsvError(null);

    try {
      const apiResponse = await api.detectCsv(selectedFile);
      setCsvResult(apiResponse);
    } catch (err) {
      console.error(err);
      setCsvError(
        err.response?.data?.detail || 
        "Failed to upload or process CSV. Ensure the format matches dataset_small or contains a 'url' column."
      );
    } finally {
      setCsvLoading(false);
    }
  };

  // Filter and paginate local results array
  const getFilteredResults = () => {
    if (!csvResult?.results) return [];
    return csvResult.results.filter((row) => {
      const matchesSearch = row.input_display.toLowerCase().includes(searchQuery.toLowerCase());
      const matchesFilter = verdictFilter === "ALL" || row.prediction === verdictFilter;
      return matchesSearch && matchesFilter;
    });
  };

  const filteredRows = getFilteredResults();
  const totalPages = Math.ceil(filteredRows.length / pageSize);
  const paginatedRows = filteredRows.slice((currentPage - 1) * pageSize, currentPage * pageSize);

  // Prepare Pie Chart data from summary stats
  const getPieData = () => {
    if (!csvResult?.summary) return [];
    const { safe_count, warn_count, phishing_count } = csvResult.summary;
    return [
      { name: "Safe", value: safe_count, color: "#22c55e" },
      { name: "Warn", value: warn_count, color: "#f59e0b" },
      { name: "Phishing", value: phishing_count, color: "#ef4444" },
    ].filter(d => d.value > 0);
  };

  const pieData = getPieData();

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-8 text-center md:text-left">
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <Shield className="h-8 w-8 text-cyber-accent glow-accent" />
          <span>Phishing URL Analyzer Console</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2">
          Lexical Tier-0 GBDT evaluation suite. Perform single link diagnostics or upload complete CSV logs for conformal batch classification.
        </p>
      </div>

      {/* Tabs Controller */}
      <div className="flex border-b border-cyber-border mb-8 max-w-md">
        <button
          onClick={() => setActiveTab("single")}
          className={`flex-1 py-3 text-sm font-medium border-b-2 font-mono transition duration-150 ${
            activeTab === "single"
              ? "text-cyber-accent border-cyber-accent"
              : "text-slate-400 border-transparent hover:text-white"
          }`}
        >
          🔍 Single URL Scan
        </button>
        <button
          onClick={() => setActiveTab("csv")}
          className={`flex-1 py-3 text-sm font-medium border-b-2 font-mono transition duration-150 ${
            activeTab === "csv"
              ? "text-cyber-accent border-cyber-accent"
              : "text-slate-400 border-transparent hover:text-white"
          }`}
        >
          📁 Batch File Upload
        </button>
      </div>

      {/* Tab content */}
      {activeTab === "single" ? (
        /* SINGLE URL SCAN VIEW */
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 animate-fadeIn">
          {/* Form */}
          <div className="lg:col-span-1 space-y-6">
            <GlassCard>
              <h2 className="text-lg font-bold text-white mb-4">Analyze URL</h2>
              
              <form onSubmit={handleSingleAnalyze} className="space-y-4">
                <div>
                  <label className="block text-xs font-mono text-cyber-muted uppercase tracking-wider mb-2">
                    Select Example
                  </label>
                  <select
                    onChange={handleSelectExample}
                    className="w-full bg-slate-900 border border-cyber-border rounded-lg px-3 py-2.5 text-sm text-slate-200 focus:outline-none focus:border-cyber-accent"
                  >
                    <option value="">-- Or enter your own URL below --</option>
                    {examples.map((ex, i) => (
                      <option key={i} value={ex.value}>
                        {ex.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-mono text-cyber-muted uppercase tracking-wider mb-2">
                    URL String
                  </label>
                  <textarea
                    value={url}
                    onChange={(e) => {
                      setUrl(e.target.value);
                      setSingleError(null);
                      setSingleResult(null);
                    }}
                    placeholder="https://example.com/login"
                    className="w-full bg-slate-900 border border-cyber-border rounded-lg px-3 py-2.5 text-sm text-slate-200 focus:outline-none focus:border-cyber-accent font-mono h-24 resize-none"
                    disabled={singleLoading}
                  />
                </div>

                <button
                  type="submit"
                  disabled={singleLoading || !url.trim()}
                  className="w-full py-3 bg-gradient-to-r from-cyber-primary to-cyber-accent text-white font-bold rounded-lg hover:shadow-glow hover:scale-[1.01] active:scale-[0.99] disabled:opacity-50 disabled:pointer-events-none transition-all duration-200 flex items-center justify-center space-x-2"
                >
                  {singleLoading ? (
                    <>
                      <Loader2 className="h-5 w-5 animate-spin" />
                      <span>Analyzing...</span>
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      <span>Analyze URL</span>
                    </>
                  )}
                </button>
              </form>
            </GlassCard>

            <GlassCard className="text-xs space-y-2 text-cyber-muted" hoverEffect={false}>
              <h4 className="font-bold text-white uppercase tracking-wider font-mono">Conformal Prediction Guarantee</h4>
              <p>
                Instead of an arbitrary 0.5 binary cut-off, FedPhish calibrates error boundaries using conformal interval thresholds.
              </p>
              <p>
                The block threshold bounds the False Positive Rate (FPR) strictly at α = 1%. Any score falling between allow/block boundaries is reported as WARN to denote classifier ambiguity.
              </p>
            </GlassCard>
          </div>

          {/* Result displaying */}
          <div className="lg:col-span-2 space-y-6">
            {singleError && (
              <GlassCard className="border-rose-500/30 bg-rose-500/5 flex flex-col items-center justify-center text-center p-12">
                <AlertCircle className="h-12 w-12 text-rose-500 mb-4" />
                <h3 className="text-lg font-bold text-white mb-2">Analysis Failed</h3>
                <p className="text-sm text-cyber-muted max-w-md mb-6">{singleError}</p>
                <button
                  onClick={handleSingleAnalyze}
                  className="px-5 py-2.5 border border-rose-500/50 text-rose-400 hover:bg-rose-500 hover:text-white rounded-md flex items-center space-x-2 transition duration-200"
                >
                  <RefreshCw className="h-4 w-4" />
                  <span>Retry Connection</span>
                </button>
              </GlassCard>
            )}

            {!singleLoading && !singleResult && !singleError && (
              <GlassCard className="flex flex-col items-center justify-center text-center p-20 border-dashed border-2 border-cyber-border/40">
                <Shield className="h-16 w-16 text-cyber-border mb-4 glow-accent opacity-20" />
                <h3 className="text-lg font-bold text-slate-400 mb-1">Awaiting URL Input</h3>
                <p className="text-xs text-cyber-muted max-w-sm">
                  Paste a URL string or select a suspicious template in the left panel to execute differential private GBDT diagnostics.
                </p>
              </GlassCard>
            )}

            {singleLoading && (
              <GlassCard className="flex flex-col items-center justify-center p-20 min-h-[380px]">
                <Loader2 className="h-10 w-10 text-cyber-accent animate-spin mb-6" />
                <h3 className="text-md font-mono text-white mb-6 uppercase tracking-widest">
                  Analyzing Security Signatures
                </h3>
                <div className="w-64 space-y-2.5 font-mono text-xs">
                  <div className={`flex items-center justify-between ${scanStep >= 1 ? "text-cyan-400" : "text-slate-600"}`}>
                    <span>✓ Parsing URL sections</span>
                    {scanStep === 1 && <Loader2 className="h-3 w-3 animate-spin" />}
                  </div>
                  <div className={`flex items-center justify-between ${scanStep >= 2 ? "text-cyan-400" : "text-slate-600"}`}>
                    <span>✓ Extracting lexical features</span>
                    {scanStep === 2 && <Loader2 className="h-3 w-3 animate-spin" />}
                  </div>
                  <div className={`flex items-center justify-between ${scanStep >= 3 ? "text-cyan-400" : "text-slate-600"}`}>
                    <span>✓ Traversing GBDT ensembles</span>
                    {scanStep === 3 && <Loader2 className="h-3 w-3 animate-spin" />}
                  </div>
                  <div className={`flex items-center justify-between ${scanStep >= 4 ? "text-cyan-400" : "text-slate-600"}`}>
                    <span>✓ Calibrating conformal boundaries</span>
                    {scanStep === 4 && <Loader2 className="h-3 w-3 animate-spin" />}
                  </div>
                </div>
              </GlassCard>
            )}

            {singleResult && !singleLoading && !singleError && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-fadeIn">
                <GlassCard className="flex flex-col justify-between">
                  <div className="flex justify-between items-start mb-4">
                    <h3 className="text-md font-bold text-white">Detection verdict</h3>
                    <div className="text-right">
                      <span className="text-[10px] font-mono text-cyber-muted uppercase tracking-wider block">Decision Latency</span>
                      <span className="text-sm font-mono text-white font-bold">{singleResult.latency_ms} ms</span>
                    </div>
                  </div>
                  
                  <ConformalGauge
                    probability={singleResult.score}
                    verdict={singleResult.prediction}
                    allowThreshold={singleResult.conformal_policy?.allow_threshold}
                    blockThreshold={singleResult.conformal_policy?.block_threshold}
                  />

                  <div className="border-t border-cyber-border pt-4 mt-6 flex justify-between text-xs font-mono text-cyber-muted">
                    <span>Model: {singleResult.model.toUpperCase()}</span>
                    <span>Confidence: <strong className={singleResult.confidence === "HIGH" ? "text-emerald-400" : "text-amber-500"}>{singleResult.confidence}</strong></span>
                  </div>
                </GlassCard>

                <div className="h-full">
                  <FeatureImportance
                    contributions={singleResult.explanation}
                    extractedFeatures={singleResult.extracted_features}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* BATCH FILE UPLOAD VIEW */
        <div className="space-y-6 animate-fadeIn">
          {/* Uploader Form */}
          <GlassCard>
            <h2 className="text-lg font-bold text-white mb-4">Batch File Upload (CSV / Excel)</h2>
            <form onSubmit={handleCsvUpload} className="flex flex-col md:flex-row items-center gap-4">
              <div className="flex-grow w-full relative">
                <input
                  type="file"
                  accept=".csv, .xlsx, .xls"
                  onChange={handleFileChange}
                  className="hidden"
                  id="csv-file-input"
                  disabled={csvLoading}
                />
                <label
                  htmlFor="csv-file-input"
                  className="flex flex-col items-center justify-center border-2 border-dashed border-cyber-border rounded-lg p-6 hover:border-cyber-accent cursor-pointer transition duration-150 w-full"
                >
                  <Upload className="h-8 w-8 text-cyber-accent mb-2" />
                  <span className="text-xs font-bold text-slate-200">
                    {selectedFile ? selectedFile.name : "Select or Drop CSV / Excel Log File"}
                  </span>
                  <span className="text-[10px] text-cyber-muted mt-1">
                    (Formats: .csv, .xlsx, .xls | Must contain a 'url' column, or dataset_small precomputed GBDT columns)
                  </span>
                </label>
              </div>
              <button
                type="submit"
                disabled={csvLoading || !selectedFile}
                className="w-full md:w-48 py-8 bg-gradient-to-r from-cyber-primary to-cyber-accent text-white font-bold rounded-lg hover:shadow-glow hover:scale-[1.01] active:scale-[0.99] disabled:opacity-50 disabled:pointer-events-none transition-all duration-200 flex flex-col items-center justify-center space-y-1"
              >
                {csvLoading ? (
                  <>
                    <Loader2 className="h-6 w-6 animate-spin" />
                    <span className="text-xs mt-1">Processing Batch...</span>
                  </>
                ) : (
                  <>
                    <FileSpreadsheet className="h-6 w-6" />
                    <span className="text-xs mt-1">Analyze File</span>
                  </>
                )}
              </button>
            </form>
          </GlassCard>

          {csvError && (
            <GlassCard className="border-rose-500/30 bg-rose-500/5 flex flex-col items-center justify-center text-center p-12">
              <AlertCircle className="h-12 w-12 text-rose-500 mb-4" />
              <h3 className="text-lg font-bold text-white mb-2">File Upload Failed</h3>
              <p className="text-sm text-cyber-muted max-w-md mb-6">{csvError}</p>
            </GlassCard>
          )}

          {/* Results Summary and Pie Chart */}
          {csvResult && !csvLoading && !csvError && (
            <div className="space-y-6">
              {/* Summary metrics row */}
              <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
                <GlassCard>
                  <span className="text-[10px] font-mono text-cyber-muted block uppercase tracking-wider mb-1">Total Records</span>
                  <span className="text-2xl font-extrabold text-white">{csvResult.summary.total_records.toLocaleString()}</span>
                </GlassCard>
                <GlassCard>
                  <span className="text-[10px] font-mono text-cyber-muted block uppercase tracking-wider mb-1">Safe Links</span>
                  <span className="text-2xl font-extrabold text-emerald-400">{csvResult.summary.safe_count.toLocaleString()}</span>
                </GlassCard>
                <GlassCard>
                  <span className="text-[10px] font-mono text-cyber-muted block uppercase tracking-wider mb-1">Warning Band</span>
                  <span className="text-2xl font-extrabold text-amber-500">{csvResult.summary.warn_count.toLocaleString()}</span>
                </GlassCard>
                <GlassCard>
                  <span className="text-[10px] font-mono text-cyber-muted block uppercase tracking-wider mb-1">Phishing Links</span>
                  <span className="text-2xl font-extrabold text-rose-500">{csvResult.summary.phishing_count.toLocaleString()}</span>
                </GlassCard>
                <GlassCard className="col-span-2 md:col-span-1">
                  <span className="text-[10px] font-mono text-cyber-muted block uppercase tracking-wider mb-1">Execution Time</span>
                  <span className="text-2xl font-extrabold text-cyan-400">{csvResult.summary.elapsed_ms.toFixed(1)} ms</span>
                </GlassCard>
              </div>

              {/* Distribution Pie Chart & Paginated Table */}
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
                {/* Pie chart */}
                <GlassCard className="lg:col-span-1 flex flex-col justify-between" hoverEffect={false}>
                  <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-widest font-mono">Verdict Distribution</h3>
                  <div className="w-full aspect-square max-h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={pieData}
                          cx="50%"
                          cy="50%"
                          innerRadius={60}
                          outerRadius={80}
                          paddingAngle={5}
                          dataKey="value"
                        >
                          {pieData.map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.color} />
                          ))}
                        </Pie>
                        <ChartTooltip contentStyle={{ backgroundColor: "#0b1020", borderColor: "#172033" }} />
                        <ChartLegend verticalAlign="bottom" height={36} />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="text-[10px] text-cyber-muted text-center mt-2 leading-relaxed">
                    Graph detailing classification percentages of all parsed records inside the batch log.
                  </p>
                </GlassCard>

                {/* Paginated results table */}
                <GlassCard className="lg:col-span-2 flex flex-col justify-between" hoverEffect={false}>
                  <div>
                    <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4 mb-6">
                      <h3 className="text-sm font-bold text-white uppercase tracking-widest font-mono">Prediction Details</h3>
                      
                      {/* Search & filters */}
                      <div className="flex flex-wrap items-center gap-2 w-full md:w-auto">
                        {/* Search bar */}
                        <div className="relative flex-grow md:flex-grow-0">
                          <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-cyber-muted" />
                          <input
                            type="text"
                            placeholder="Search log..."
                            value={searchQuery}
                            onChange={(e) => { setSearchQuery(e.target.value); setCurrentPage(1); }}
                            className="bg-slate-900 border border-cyber-border rounded-md pl-8 pr-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyber-accent w-full"
                          />
                        </div>
                        {/* Filter */}
                        <select
                          value={verdictFilter}
                          onChange={(e) => { setVerdictFilter(e.target.value); setCurrentPage(1); }}
                          className="bg-slate-900 border border-cyber-border rounded-md px-2 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyber-accent"
                        >
                          <option value="ALL">All Verdicts</option>
                          <option value="SAFE">Safe Only</option>
                          <option value="WARN">Warn Only</option>
                          <option value="PHISHING">Phishing Only</option>
                        </select>
                      </div>
                    </div>

                    {/* Table */}
                    <div className="overflow-x-auto">
                      <table className="min-w-full text-xs font-mono text-left">
                        <thead>
                          <tr className="border-b border-cyber-border text-cyber-muted">
                            <th className="py-2 px-1 text-center w-12">Index</th>
                            <th className="py-2 px-2">Identifier / URL Input</th>
                            <th className="py-2 px-2 text-right">Raw GBDT Score</th>
                            <th className="py-2 px-2 text-center w-24">Verdict</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-cyber-border/40 text-slate-300">
                          {paginatedRows.length === 0 ? (
                            <tr>
                              <td colSpan="4" className="text-center py-8 text-cyber-muted">No records match the filter criteria.</td>
                            </tr>
                          ) : (
                            paginatedRows.map((row) => {
                              const badgeStyle = row.prediction === "SAFE" 
                                ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20" 
                                : row.prediction === "WARN" 
                                ? "bg-amber-500/10 text-amber-400 border border-amber-500/20" 
                                : "bg-rose-500/10 text-rose-400 border border-rose-500/20";
                              return (
                                <tr key={row.index} className="hover:bg-slate-800/10">
                                  <td className="py-2.5 px-1 text-center text-cyber-muted">{row.index}</td>
                                  <td className="py-2.5 px-2 truncate max-w-xs md:max-w-md" title={row.input_display}>
                                    {row.input_display}
                                  </td>
                                  <td className="py-2.5 px-2 text-right font-mono text-slate-100">{(row.score * 100).toFixed(2)}%</td>
                                  <td className="py-2.5 px-2 text-center">
                                    <span className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-bold ${badgeStyle}`}>
                                      {row.prediction}
                                    </span>
                                  </td>
                                </tr>
                              );
                            })
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Pagination controller */}
                  {totalPages > 1 && (
                    <div className="flex items-center justify-between border-t border-cyber-border/40 pt-4 mt-4 text-[10px] text-cyber-muted">
                      <span>
                        Showing {(currentPage - 1) * pageSize + 1} to {Math.min(currentPage * pageSize, filteredRows.length)} of {filteredRows.length} entries
                      </span>
                      <div className="flex items-center space-x-1">
                        <button
                          onClick={() => setCurrentPage(prev => Math.max(prev - 1, 1))}
                          disabled={currentPage === 1}
                          className="p-1 border border-cyber-border rounded hover:bg-slate-800 disabled:opacity-30 disabled:pointer-events-none transition duration-150"
                        >
                          <ChevronLeft className="h-3 w-3 text-white" />
                        </button>
                        <span className="px-2 font-bold text-white">Page {currentPage} of {totalPages}</span>
                        <button
                          onClick={() => setCurrentPage(prev => Math.min(prev + 1, totalPages))}
                          disabled={currentPage === totalPages}
                          className="p-1 border border-cyber-border rounded hover:bg-slate-800 disabled:opacity-30 disabled:pointer-events-none transition duration-150"
                        >
                          <ChevronRight className="h-3 w-3 text-white" />
                        </button>
                      </div>
                    </div>
                  )}
                </GlassCard>
              </div>
            </div>
          )}

          {!csvLoading && !csvResult && !csvError && (
            <GlassCard className="flex flex-col items-center justify-center text-center p-20 border-dashed border-2 border-cyber-border/40">
              <FileSpreadsheet className="h-16 w-16 text-cyber-border mb-4 glow-accent opacity-20" />
              <h3 className="text-lg font-bold text-slate-400 mb-1">Awaiting Batch File</h3>
              <p className="text-xs text-cyber-muted max-w-sm">
                Select your batch log containing raw URLs or GBDT precomputed features to classify multiple records.
              </p>
            </GlassCard>
          )}

          {csvLoading && (
            <GlassCard className="flex flex-col items-center justify-center p-20 min-h-[380px]">
              <Loader2 className="h-10 w-10 text-cyber-accent animate-spin mb-6" />
              <h3 className="text-md font-mono text-white mb-2 uppercase tracking-widest text-center">
                Processing Batch Detections
              </h3>
              <p className="text-xs text-cyber-muted text-center max-w-xs leading-relaxed animate-pulse">
                Reading file logs, executing GBDT featurizer, applying noise perturbations, and running conformal predictions...
              </p>
            </GlassCard>
          )}
        </div>
      )}
    </div>
  );
};

export default Detect;
