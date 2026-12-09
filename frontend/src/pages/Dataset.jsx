import React, { useState, useEffect } from "react";
import { Link } from "react-router-dom";
import {
  Database,
  FileSpreadsheet,
  Download,
  ExternalLink,
  Copy,
  Check,
  CheckCircle2,
  AlertTriangle,
  Layers,
  ShieldCheck,
  FileText,
  Sparkles,
  Clock,
  ArrowRight,
  Search,
  Filter,
  Info,
  ChevronRight
} from "lucide-react";
import api from "../services/api";
import GlassCard from "../components/GlassCard";
import SkeletonLoader from "../components/SkeletonLoader";

export const Dataset = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [copiedUrl, setCopiedUrl] = useState(null);
  const [urlFilter, setUrlFilter] = useState("ALL"); // ALL, legitimate, phishing
  const [searchQuery, setSearchQuery] = useState("");

  useEffect(() => {
    const fetchDataset = async () => {
      try {
        const res = await api.getDatasetInfo();
        setData(res);
      } catch (err) {
        console.error("Failed to load dataset metadata:", err);
      } finally {
        setLoading(false);
      }
    };
    fetchDataset();
  }, []);

  const handleCopy = (url) => {
    navigator.clipboard.writeText(url);
    setCopiedUrl(url);
    setTimeout(() => setCopiedUrl(null), 2000);
  };

  // Fallback sample URLs if API is offline or returns empty
  const defaultSamples = [
    { url: "http://www.crestonwood.com/router.php", status: "legitimate", length_url: 37, nb_dots: 3, nb_hyphens: 0 },
    { url: "http://rgipt.ac.in", status: "legitimate", length_url: 18, nb_dots: 2, nb_hyphens: 0 },
    { url: "http://www.iracing.com/tracks/gateway-motorsports-park/", status: "legitimate", length_url: 55, nb_dots: 2, nb_hyphens: 3 },
    { url: "http://www.mutuo.it", status: "legitimate", length_url: 19, nb_dots: 2, nb_hyphens: 0 },
    { url: "http://vamoaestudiarmedicina.blogspot.com/", status: "legitimate", length_url: 42, nb_dots: 2, nb_hyphens: 0 },
    { url: "https://parade.com/425836/joshwigler/the-amazing-race-host-phil-keoghan-previews-the-season-27-premiere/", status: "legitimate", length_url: 100, nb_dots: 1, nb_hyphens: 11 },
    { url: "https://www.lifewire.com/tcp-port-21-818146", status: "legitimate", length_url: 43, nb_dots: 2, nb_hyphens: 3 },
    { url: "https://www.chiefarchitect.com/", status: "legitimate", length_url: 30, nb_dots: 2, nb_hyphens: 0 },
    { url: "http://shadetreetechnology.com/V4/validation/a111aedc8ae390eabcfa130e041a10a4", status: "phishing", length_url: 70, nb_dots: 1, nb_hyphens: 0 },
    { url: "https://support-appleld.com.secureupdate.duilawyeryork.com/ap/89e6a3b4b063b8d/", status: "phishing", length_url: 79, nb_dots: 4, nb_hyphens: 1 },
    { url: "http://appleid.apple.com-app.es/", status: "phishing", length_url: 32, nb_dots: 3, nb_hyphens: 1 },
    { url: "http://www.shadetreetechnology.com/V4/validation/ba4b8bddd7958ecb8772c836c2969531", status: "phishing", length_url: 74, nb_dots: 2, nb_hyphens: 0 },
    { url: "http://html.house/l7ceeid6.html", status: "phishing", length_url: 31, nb_dots: 2, nb_hyphens: 0 },
    { url: "http://wave.progressfilm.co.uk/time3/?logon=myposte", status: "phishing", length_url: 52, nb_dots: 4, nb_hyphens: 0 },
    { url: "http://support-appleld.com.secureupdate.duilawyeryork.com/ap/bb14d7ff1fcbf29", status: "phishing", length_url: 76, nb_dots: 4, nb_hyphens: 1 },
    { url: "http://mno.naomigoff.com/Apollo/bc28a52c2070ca93176244f59e1f19c6", status: "phishing", length_url: 64, nb_dots: 2, nb_hyphens: 0 }
  ];

  const samplesToDisplay = (data?.samples && data.samples.length > 0) ? data.samples : defaultSamples;

  const filteredSamples = samplesToDisplay.filter((sample) => {
    const matchesFilter = urlFilter === "ALL" || sample.status.toLowerCase() === urlFilter.toLowerCase();
    const matchesSearch = sample.url.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesFilter && matchesSearch;
  });

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 relative z-10">
      {/* Header */}
      <div className="mb-10 text-center md:text-left">
        <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-cyber-accent/10 border border-cyber-accent/20 text-cyber-accent text-xs font-mono mb-3">
          <Database className="h-3.5 w-3.5" />
          <span>Research Data Catalog & Sample Templates</span>
        </div>
        <h1 className="text-3xl font-extrabold text-white flex items-center justify-center md:justify-start space-x-3">
          <span>Benchmark Datasets & Evaluation Files</span>
        </h1>
        <p className="text-cyber-muted text-sm mt-2 max-w-3xl">
          FedPhish is rigorously trained and calibrated on standardized open-access phishing corpora. Explore the dataset taxonomy, inspect sample URLs, and download pre-formatted test spreadsheets for batch classification.
        </p>
      </div>

      {/* Overview Stats Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-10">
        <GlassCard>
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-mono text-cyber-muted uppercase tracking-wider">Primary Corpus</span>
            <Database className="h-4 w-4 text-cyber-accent" />
          </div>
          <p className="text-2xl font-bold text-white mt-2">58,645</p>
          <p className="text-xs text-cyber-muted mt-0.5">Vrbančič et al. (111 features)</p>
          <span className="inline-block mt-2 px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
            57,405 deduplicated
          </span>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-mono text-cyber-muted uppercase tracking-wider">Secondary Corpus</span>
            <Layers className="h-4 w-4 text-cyan-400" />
          </div>
          <p className="text-2xl font-bold text-white mt-2">11,430</p>
          <p className="text-xs text-cyber-muted mt-0.5">Hannousse & Yahiouche (89 feats)</p>
          <span className="inline-block mt-2 px-2 py-0.5 rounded text-[10px] font-mono bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
            50% / 50% balanced
          </span>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-mono text-cyber-muted uppercase tracking-wider">Feature Latency</span>
            <Clock className="h-4 w-4 text-amber-400" />
          </div>
          <p className="text-2xl font-bold text-amber-400 mt-2">~0.02 ms</p>
          <p className="text-xs text-cyber-muted mt-0.5">Tier-0 Lexical in-browser</p>
          <span className="inline-block mt-2 px-2 py-0.5 rounded text-[10px] font-mono bg-amber-500/10 text-amber-400 border border-amber-500/20">
            Zero network lookups
          </span>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-mono text-cyber-muted uppercase tracking-wider">Split Protocol</span>
            <ShieldCheck className="h-4 w-4 text-purple-400" />
          </div>
          <p className="text-2xl font-bold text-purple-400 mt-2">70 / 10 / 20</p>
          <p className="text-xs text-cyber-muted mt-0.5">Train / Calibrate / Test</p>
          <span className="inline-block mt-2 px-2 py-0.5 rounded text-[10px] font-mono bg-purple-500/10 text-purple-400 border border-purple-500/20">
            Dirichlet non-IID clients
          </span>
        </GlassCard>
      </div>

      {/* DOWNLOAD SAMPLE SPREADSHEETS FOR BATCH CLASSIFICATION (PROMINENT SECTION) */}
      <div className="mb-12">
        <GlassCard className="border-cyber-accent/30 bg-gradient-to-br from-cyber-surface via-cyber-surface/90 to-cyber-accent/5 p-6 md:p-8">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
            <div className="space-y-3 max-w-2xl">
              <div className="inline-flex items-center space-x-2 px-2.5 py-1 rounded bg-cyber-accent/20 text-cyber-accent text-xs font-mono font-bold">
                <FileSpreadsheet className="h-4 w-4" />
                <span>Ready-To-Upload Test Files</span>
              </div>
              <h2 className="text-xl md:text-2xl font-bold text-white">
                Download Sample Spreadsheets for Batch Upload
              </h2>
              <p className="text-sm text-cyber-muted leading-relaxed">
                Want to test the <strong className="text-slate-200">Batch File Upload</strong> feature on the Analyzer page? We've prepared curated sample datasets in both <strong className="text-cyber-accent">Excel (.xlsx)</strong> and <strong className="text-cyber-accent">CSV (.csv)</strong> formats containing genuine phishing and legitimate links from the research benchmark.
              </p>
            </div>

            {/* Quick action buttons */}
            <div className="flex flex-wrap gap-3 sm:flex-nowrap lg:flex-col lg:w-72">
              <a
                href="/sample_batch_urls.xlsx"
                download="sample_batch_urls.xlsx"
                className="flex-1 lg:w-full inline-flex items-center justify-center px-4 py-3 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold rounded-lg shadow-lg hover:shadow-emerald-500/20 transition duration-200 space-x-2"
              >
                <FileSpreadsheet className="h-4 w-4" />
                <span>Download Sample Excel (.xlsx)</span>
                <Download className="h-3.5 w-3.5 opacity-70" />
              </a>

              <a
                href="/sample_batch_urls.csv"
                download="sample_batch_urls.csv"
                className="flex-1 lg:w-full inline-flex items-center justify-center px-4 py-3 bg-slate-800 hover:bg-slate-700 border border-cyber-border text-white text-xs font-bold rounded-lg hover:border-cyber-accent transition duration-200 space-x-2"
              >
                <FileText className="h-4 w-4 text-cyber-accent" />
                <span>Download Sample CSV (.csv)</span>
                <Download className="h-3.5 w-3.5 opacity-70" />
              </a>

              <Link
                to="/detect?tab=csv"
                className="w-full inline-flex items-center justify-center px-4 py-2.5 bg-cyber-accent/10 border border-cyber-accent text-cyber-accent hover:bg-cyber-accent hover:text-cyber-bg text-xs font-bold rounded-lg transition duration-200 space-x-2"
              >
                <span>Upload to Batch Scanner</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          {/* SPREADSHEET PREVIEW CARD */}
          <div className="mt-6 pt-6 border-t border-cyber-border/60">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-mono text-cyber-muted uppercase tracking-wider flex items-center space-x-2">
                <FileSpreadsheet className="h-3.5 w-3.5 text-emerald-400" />
                <span>In-Line Preview of <code className="text-slate-200">sample_batch_urls.xlsx</code> (24 records)</span>
              </span>
              <span className="text-[10px] font-mono text-cyber-muted">Columns: url</span>
            </div>

            <div className="overflow-x-auto rounded-lg border border-cyber-border bg-slate-950/60">
              <table className="min-w-full text-xs font-mono text-left">
                <thead>
                  <tr className="bg-slate-900/80 border-b border-cyber-border text-slate-400">
                    <th className="py-2 px-3 w-12 text-center text-cyber-muted">#</th>
                    <th className="py-2 px-3 text-emerald-400 font-bold">url</th>
                    <th className="py-2 px-3 w-32 text-center text-slate-400">Ground Truth</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-cyber-border/40 text-slate-300">
                  {defaultSamples.slice(0, 5).map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/30">
                      <td className="py-2 px-3 text-center text-cyber-muted">{idx + 1}</td>
                      <td className="py-2 px-3 truncate max-w-md text-slate-200">{row.url}</td>
                      <td className="py-2 px-3 text-center">
                        <span className={`inline-block px-1.5 py-0.5 rounded text-[10px] font-bold ${
                          row.status === "legitimate"
                            ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                            : "bg-rose-500/10 text-rose-400 border border-rose-500/20"
                        }`}>
                          {row.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                  <tr>
                    <td colSpan="3" className="py-2 px-3 text-center text-[10px] text-cyber-muted bg-slate-900/40 italic">
                      + 19 more rows included in the downloadable file...
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </GlassCard>
      </div>

      {/* INTERACTIVE EXAMPLE URLS EXPLORER */}
      <div className="mb-12">
        <GlassCard>
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center space-x-2">
                <Sparkles className="h-5 w-5 text-cyber-accent" />
                <span>Example URLs from Secondary Dataset</span>
              </h2>
              <p className="text-xs text-cyber-muted mt-1">
                Real URL strings extracted from <code className="text-slate-300 font-mono">dataset_B_05_2020.csv</code>. Click "Test in Analyzer" to run immediate live inference.
              </p>
            </div>

            {/* Filter controls & Search */}
            <div className="flex flex-wrap items-center gap-3">
              <div className="relative">
                <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-cyber-muted" />
                <input
                  type="text"
                  placeholder="Search URLs..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="bg-slate-900 border border-cyber-border rounded-md pl-8 pr-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyber-accent w-48 sm:w-64"
                />
              </div>

              <div className="flex rounded-md bg-slate-900 border border-cyber-border p-0.5 text-xs">
                <button
                  onClick={() => setUrlFilter("ALL")}
                  className={`px-3 py-1 rounded transition ${urlFilter === "ALL" ? "bg-cyber-accent text-cyber-bg font-bold" : "text-slate-400 hover:text-white"}`}
                >
                  All ({samplesToDisplay.length})
                </button>
                <button
                  onClick={() => setUrlFilter("legitimate")}
                  className={`px-3 py-1 rounded transition ${urlFilter === "legitimate" ? "bg-emerald-500 text-white font-bold" : "text-slate-400 hover:text-white"}`}
                >
                  Legitimate
                </button>
                <button
                  onClick={() => setUrlFilter("phishing")}
                  className={`px-3 py-1 rounded transition ${urlFilter === "phishing" ? "bg-rose-500 text-white font-bold" : "text-slate-400 hover:text-white"}`}
                >
                  Phishing
                </button>
              </div>
            </div>
          </div>

          {/* Table of Sample URLs */}
          <div className="overflow-x-auto">
            <table className="min-w-full text-xs font-mono text-left">
              <thead>
                <tr className="border-b border-cyber-border text-cyber-muted">
                  <th className="py-2 px-2 text-center w-12">#</th>
                  <th className="py-2 px-3">URL String</th>
                  <th className="py-2 px-3 w-28 text-center">Dataset Label</th>
                  <th className="py-2 px-2 text-right w-20">Length</th>
                  <th className="py-2 px-2 text-right w-16">Dots</th>
                  <th className="py-2 px-2 text-right w-16">Hyphens</th>
                  <th className="py-2 px-3 text-center w-36">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-cyber-border/40 text-slate-300">
                {filteredSamples.length === 0 ? (
                  <tr>
                    <td colSpan="7" className="text-center py-8 text-cyber-muted">
                      No matching URLs found for query "{searchQuery}".
                    </td>
                  </tr>
                ) : (
                  filteredSamples.map((item, idx) => {
                    const isLegit = item.status.toLowerCase() === "legitimate";
                    const isCopied = copiedUrl === item.url;
                    return (
                      <tr key={idx} className="hover:bg-slate-800/30 transition duration-150">
                        <td className="py-2.5 px-2 text-center text-cyber-muted">{idx + 1}</td>
                        <td className="py-2.5 px-3">
                          <span className="text-slate-200 block truncate max-w-sm sm:max-w-md lg:max-w-lg" title={item.url}>
                            {item.url}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-center">
                          <span
                            className={`inline-block px-2 py-0.5 rounded text-[10px] font-bold ${
                              isLegit
                                ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                                : "bg-rose-500/10 text-rose-400 border border-rose-500/20"
                            }`}
                          >
                            {item.status.toUpperCase()}
                          </span>
                        </td>
                        <td className="py-2.5 px-2 text-right text-slate-400">{item.length_url}</td>
                        <td className="py-2.5 px-2 text-right text-slate-400">{item.nb_dots}</td>
                        <td className="py-2.5 px-2 text-right text-slate-400">{item.nb_hyphens}</td>
                        <td className="py-2.5 px-3 text-center">
                          <div className="flex items-center justify-center space-x-2">
                            <button
                              onClick={() => handleCopy(item.url)}
                              title="Copy URL"
                              className="p-1 rounded border border-cyber-border hover:bg-slate-800 text-slate-300 hover:text-white transition"
                            >
                              {isCopied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                            </button>
                            <Link
                              to={`/detect?url=${encodeURIComponent(item.url)}`}
                              className="inline-flex items-center space-x-1 px-2 py-1 rounded bg-cyber-accent/10 border border-cyber-accent/30 text-cyber-accent hover:bg-cyber-accent hover:text-cyber-bg text-[10px] font-bold transition"
                            >
                              <span>Test</span>
                              <ExternalLink className="h-2.5 w-2.5" />
                            </Link>
                          </div>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </GlassCard>
      </div>

      {/* METHODOLOGY & DATASET DEEP-DIVE CARDS */}
      <div className="space-y-6">
        <h2 className="text-xl font-bold text-white flex items-center space-x-2">
          <Info className="h-5 w-5 text-cyber-accent" />
          <span>Dataset Preprocessing & Integrity Protocol</span>
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Card 1: Sentinels */}
          <GlassCard>
            <div className="h-8 w-8 rounded-lg bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-amber-400 font-bold mb-3 font-mono">
              -1
            </div>
            <h3 className="text-base font-bold text-white mb-2">1. Sentinel Translation (-1)</h3>
            <p className="text-xs text-cyber-muted leading-relaxed mb-3">
              66 columns in <code className="text-slate-300">dataset_small.csv</code> use <code className="text-amber-400">-1</code> to denote failed DNS or expired WHOIS lookups.
            </p>
            <p className="text-xs text-cyber-muted leading-relaxed">
              Feeding <code className="text-amber-400">-1</code> to models treats unmeasurable domains as numerical values just below zero. FedPhish translates sentinels to explicit <strong className="text-slate-200">NaNs</strong> with dedicated missing indicator columns, enabling GBDT trees to learn explicit default branching.
            </p>
          </GlassCard>

          {/* Card 2: Deduplication */}
          <GlassCard>
            <div className="h-8 w-8 rounded-lg bg-rose-500/10 border border-rose-500/20 flex items-center justify-center text-rose-400 font-bold mb-3 font-mono">
              1.2k
            </div>
            <h3 className="text-base font-bold text-white mb-2">2. Deduplication Integrity</h3>
            <p className="text-xs text-cyber-muted leading-relaxed mb-3">
              The raw corpus contains <strong className="text-rose-400">1,240 exact duplicate rows</strong>. Splitting before deduplication causes the same records to appear in both training and test sets.
            </p>
            <p className="text-xs text-cyber-muted leading-relaxed">
              This data leakage falsely inflates model accuracy by ~1%. FedPhish strictly purges duplicates <em>before</em> any partitioning, ensuring authentic generalisation checks.
            </p>
          </GlassCard>

          {/* Card 3: Constant Columns */}
          <GlassCard>
            <div className="h-8 w-8 rounded-lg bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-cyan-400 font-bold mb-3 font-mono">
              20
            </div>
            <h3 className="text-base font-bold text-white mb-2">3. Zero-Variance Columns</h3>
            <p className="text-xs text-cyber-muted leading-relaxed mb-3">
              20 punctuation counters (e.g. <code className="text-slate-300">qty_slash_domain</code>, <code className="text-slate-300">qty_dollar_file</code>) are identical across all 58,645 rows.
            </p>
            <p className="text-xs text-cyber-muted leading-relaxed">
              These zero-variance columns carry zero entropy and are dropped. FedPhish then engineers <strong className="text-cyan-400">14 informative ratios</strong> (e.g., slash density, dot density, vowel ratios) to boost representation.
            </p>
          </GlassCard>
        </div>

        {/* FEATURE COST TIERS ARCHITECTURE TABLE */}
        <GlassCard className="mt-6">
          <h3 className="text-base font-bold text-white mb-2 flex items-center space-x-2">
            <Layers className="h-4 w-4 text-cyber-accent" />
            <span>Feature Cost Tier Architecture</span>
          </h3>
          <p className="text-xs text-cyber-muted mb-4">
            Features are categorized by their real-world acquisition latency. A client browser extension cannot wait 500ms for WHOIS queries before rendering a webpage.
          </p>

          <div className="overflow-x-auto">
            <table className="min-w-full text-xs font-mono text-left">
              <thead>
                <tr className="border-b border-cyber-border text-cyber-muted bg-slate-900/60">
                  <th className="py-2.5 px-3">Tier</th>
                  <th className="py-2.5 px-3">Feature Source</th>
                  <th className="py-2.5 px-3 text-right">Serving Latency</th>
                  <th className="py-2.5 px-3 text-center">In-Browser Deployable</th>
                  <th className="py-2.5 px-3">Description & FedPhish Model Used</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-cyber-border/40 text-slate-300">
                <tr className="bg-emerald-500/5 hover:bg-emerald-500/10">
                  <td className="py-3 px-3 font-bold text-emerald-400">Tier 0</td>
                  <td className="py-3 px-3 text-white">URL String Alone</td>
                  <td className="py-3 px-3 text-right font-bold text-emerald-400">~0.02 ms</td>
                  <td className="py-3 px-3 text-center">
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
                      ✓ YES
                    </span>
                  </td>
                  <td className="py-3 px-3 text-xs text-slate-300 font-sans">
                    Lexical traits parsed on-device (dot counts, ratios). Served by the live FedPhish browser console.
                  </td>
                </tr>
                <tr className="hover:bg-slate-800/30">
                  <td className="py-3 px-3 font-bold text-cyan-400">Tier 1</td>
                  <td className="py-3 px-3 text-white">DNS & TLS Lookups</td>
                  <td className="py-3 px-3 text-right font-bold text-cyan-400">~35.0 ms</td>
                  <td className="py-3 px-3 text-center">
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold bg-rose-500/20 text-rose-400 border border-rose-500/30">
                      ✕ NO
                    </span>
                  </td>
                  <td className="py-3 px-3 text-xs text-slate-300 font-sans">
                    Resolvability, MX/NS record counts, TLS cert validity checks. Requires live external network resolution.
                  </td>
                </tr>
                <tr className="hover:bg-slate-800/30">
                  <td className="py-3 px-3 font-bold text-purple-400">Tier 2</td>
                  <td className="py-3 px-3 text-white">WHOIS & HTTP Fetch</td>
                  <td className="py-3 px-3 text-right font-bold text-purple-400">~450.0 ms</td>
                  <td className="py-3 px-3 text-center">
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold bg-rose-500/20 text-rose-400 border border-rose-500/30">
                      ✕ NO
                    </span>
                  </td>
                  <td className="py-3 px-3 text-xs text-slate-300 font-sans">
                    Domain registration age, ASN, HTML response content. High latency overhead, reserved for offline inspection.
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </GlassCard>
      </div>
    </div>
  );
};

export default Dataset;
