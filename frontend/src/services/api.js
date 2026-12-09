import axios from "axios";

// Read API URL from environment, fallback to localhost:8000
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const client = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 10000, // 10s timeout
});

export const api = {
  getHealth: async () => {
    const res = await client.get("/api/health");
    return res.data;
  },

  detectUrl: async (url) => {
    const res = await client.post("/api/detect", { url });
    return res.data;
  },

  detectCsv: async (file) => {
    const formData = new FormData();
    formData.append("file", file);
    const res = await client.post("/api/detect/csv", formData, {
      headers: {
        "Content-Type": "multipart/form-data",
      },
      timeout: 60000,
    });
    return res.data;
  },

  getModelStatus: async () => {
    const res = await client.get("/api/model/status");
    return res.data;
  },

  getAnalytics: async () => {
    const res = await client.get("/api/analytics");
    return res.data;
  },

  getDatasetInfo: async () => {
    const res = await client.get("/api/dataset/info");
    return res.data;
  },

  getExperiments: async () => {
    const res = await client.get("/api/experiments");
    return res.data;
  },

  getExperimentDetails: async (id) => {
    const res = await client.get(`/api/experiments/${id}`);
    return res.data;
  },

  getFederationStatus: async () => {
    const res = await client.get("/api/federation/status");
    return res.data;
  },

  getPrivacyDetails: async () => {
    const res = await client.get("/api/privacy");
    return res.data;
  },

  getEfficiencyDetails: async () => {
    const res = await client.get("/api/efficiency");
    return res.data;
  },
};

export default api;
