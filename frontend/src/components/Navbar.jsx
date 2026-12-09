import React, { useState, useEffect, useRef } from "react";
import { Link, useLocation } from "react-router-dom";
import { Shield, Menu, X, ChevronDown, Activity, Cpu, LineChart, FileText, Lock, FlaskConical, Settings, HelpCircle, Network } from "lucide-react";

export const Navbar = () => {
  const [isOpen, setIsOpen] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const location = useLocation();
  const dropdownRef = useRef(null);

  // Close dropdown on click outside
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const handleAnalyzeClick = (e) => {
    if (location.pathname === "/detect") {
      e.preventDefault();
      const submitBtn = document.querySelector('form button[type="submit"]');
      if (submitBtn) {
        submitBtn.click();
      }
    }
    setIsOpen(false);
  };


  const navLinks = [
    { name: "Home", path: "/" },
    { name: "Detect", path: "/detect" },
    { name: "Dataset", path: "/dataset" },
    { name: "Federation", path: "/federation" },
    { name: "Analytics", path: "/analytics" },
    { name: "Research", path: "/research" },
  ];

  const moreLinks = [
    { name: "Privacy Center", path: "/privacy", icon: Lock },
    { name: "Experiments", path: "/experiments", icon: FlaskConical },
    { name: "Efficiency & Tiers", path: "/efficiency", icon: Cpu },
  ];

  const isActive = (path) => location.pathname === path;

  return (
    <nav className="glass-panel border-b border-cyber-border sticky top-0 z-50 transition-all duration-300">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo */}
          <div className="flex-shrink-0 flex items-center">
            <Link to="/" className="flex items-center space-x-2 text-white font-bold text-lg tracking-wide transition duration-300 hover:text-cyber-accent">
              <Shield className="h-6 w-6 text-cyber-accent glow-accent" />
              <span>Fed<span className="text-cyber-accent">Phish</span></span>
            </Link>
          </div>

          {/* Desktop Navigation */}
          <div className="hidden md:flex items-center space-x-4">
            {navLinks.map((link) => (
              <Link
                key={link.name}
                to={link.path}
                className={`px-3 py-2 rounded-md text-sm font-medium transition-all duration-200 ${
                  isActive(link.path)
                    ? "text-cyber-accent border-b-2 border-cyber-accent rounded-b-none"
                    : "text-slate-300 hover:text-white hover:bg-slate-800/40"
                }`}
              >
                {link.name}
              </Link>
            ))}

            {/* Dropdown for More */}
            <div className="relative" ref={dropdownRef}>
              <button
                onClick={() => setDropdownOpen(!dropdownOpen)}
                className={`flex items-center space-x-1 px-3 py-2 rounded-md text-sm font-medium text-slate-300 hover:text-white hover:bg-slate-800/40 transition duration-200 ${
                  moreLinks.some(link => isActive(link.path)) ? "text-cyber-accent" : ""
                }`}
              >
                <span>More</span>
                <ChevronDown className={`h-4 w-4 transform transition-transform duration-200 ${dropdownOpen ? "rotate-180" : ""}`} />
              </button>

              {dropdownOpen && (
                <div className="absolute right-0 mt-2 w-56 rounded-md shadow-lg bg-cyber-surface border border-cyber-border ring-1 ring-black ring-opacity-5 focus:outline-none z-50">
                  <div className="py-1">
                    {moreLinks.map((link) => {
                      const Icon = link.icon;
                      return (
                        <Link
                          key={link.name}
                          to={link.path}
                          onClick={() => setDropdownOpen(false)}
                          className={`flex items-center px-4 py-2 text-sm text-slate-300 hover:bg-slate-800 hover:text-white transition duration-150 ${
                            isActive(link.path) ? "text-cyber-accent bg-slate-800/50" : ""
                          }`}
                        >
                          <Icon className="mr-3 h-4 w-4 text-cyber-accent" />
                          {link.name}
                        </Link>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Analyze Button */}
          <div className="hidden md:block">
            <Link
              to="/detect"
              onClick={handleAnalyzeClick}
              className="inline-flex items-center justify-center px-4 py-2 border border-cyber-accent text-sm font-medium rounded-md text-cyber-accent bg-transparent hover:bg-cyber-accent hover:text-cyber-bg shadow-glow transition duration-300"
            >
              Analyze URL
            </Link>
          </div>

          {/* Mobile menu button */}
          <div className="md:hidden flex items-center">
            <button
              onClick={() => setIsOpen(!isOpen)}
              className="inline-flex items-center justify-center p-2 rounded-md text-slate-400 hover:text-white hover:bg-slate-800/50 focus:outline-none"
            >
              {isOpen ? <X className="h-6 w-6" /> : <Menu className="h-6 w-6" />}
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Menu */}
      {isOpen && (
        <div className="md:hidden bg-cyber-bg/95 border-b border-cyber-border">
          <div className="px-2 pt-2 pb-3 space-y-1 sm:px-3">
            {navLinks.map((link) => (
              <Link
                key={link.name}
                to={link.path}
                onClick={() => setIsOpen(false)}
                className={`block px-3 py-2 rounded-md text-base font-medium ${
                  isActive(link.path)
                    ? "text-cyber-accent bg-slate-900"
                    : "text-slate-300 hover:text-white hover:bg-slate-800/50"
                }`}
              >
                {link.name}
              </Link>
            ))}
            <div className="border-t border-cyber-border my-2"></div>
            {moreLinks.map((link) => (
              <Link
                key={link.name}
                to={link.path}
                onClick={() => setIsOpen(false)}
                className={`block px-3 py-2 rounded-md text-base font-medium ${
                  isActive(link.path)
                    ? "text-cyber-accent bg-slate-900"
                    : "text-slate-300 hover:text-white hover:bg-slate-800/50"
                }`}
              >
                {link.name}
              </Link>
            ))}
            <div className="pt-4 pb-2">
              <Link
                to="/detect"
                onClick={handleAnalyzeClick}
                className="block text-center w-full px-4 py-2 border border-cyber-accent text-base font-medium rounded-md text-cyber-accent bg-transparent hover:bg-cyber-accent hover:text-cyber-bg transition duration-200"
              >
                Analyze URL
              </Link>
            </div>
          </div>
        </div>
      )}
    </nav>
  );
};

export default Navbar;
