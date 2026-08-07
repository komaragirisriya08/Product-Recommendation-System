import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

function App() {
  const [products, setProducts] = useState([]);
  const [selectedProduct, setSelectedProduct] = useState('');
  const [modelChoice, setModelChoice] = useState('KMeans');
  const [recommendations, setRecommendations] = useState([]);
  const [clusterId, setClusterId] = useState('N/A');
  const [loading, setLoading] = useState(false);
  const [fetchingProducts, setFetchingProducts] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    axios.get(`${API_BASE_URL}/api/products/`)
      .then(res => {
        if (res.data.product_ids && res.data.product_ids.length > 0) {
          setProducts(res.data.product_ids);
          setSelectedProduct(res.data.product_ids[0]);
          setError('');
        } else {
          setError('No product IDs returned from backend API.');
        }
      })
      .catch(err => {
        console.error("Backend connection error:", err);
        setError(`Cannot connect to Django API server at ${API_BASE_URL}. Ensure the backend service is active.`);
      })
      .finally(() => {
        setFetchingProducts(false);
      });
  }, []);

  const handleGetRecommendations = async (e) => {
    e.preventDefault();
    if (!selectedProduct) return;

    setLoading(true);
    setError('');
    try {
      const response = await axios.get(
        `${API_BASE_URL}/api/recommend/?product_id=${selectedProduct}&model_choice=${modelChoice}&top_n=10`
      );
      setRecommendations(response.data.recommendations || []);
      setClusterId(response.data.cluster_id !== undefined ? response.data.cluster_id : 'N/A');
    } catch (err) {
      console.error("Recommendation fetch error:", err);
      setError('Failed to fetch recommendations from backend server.');
      setRecommendations([]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="dashboard-container">
      <header className="dashboard-header">
        <h1 className="dashboard-title">Product Intelligence Engine</h1>
        <p className="dashboard-subtitle">Real-time ML recommendation analysis & cluster insights</p>
      </header>

      {error && <div className="alert-error">{error}</div>}

      <div className="control-card">
        {fetchingProducts ? (
          <div className="loading-state">Connecting to recommendation backend...</div>
        ) : (
          <form onSubmit={handleGetRecommendations} className="control-grid">
            <div className="form-group">
              <label className="form-label">Select Product ID</label>
              <select
                className="custom-select"
                value={selectedProduct}
                onChange={(e) => setSelectedProduct(e.target.value)}
              >
                {products.map((pid, idx) => (
                  <option key={idx} value={pid}>{pid}</option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label">Model Algorithm</label>
              <select
                className="custom-select"
                value={modelChoice}
                onChange={(e) => setModelChoice(e.target.value)}
              >
                <option value="KMeans">K-Means Clustering</option>
                <option value="Agglomerative">Agglomerative Clustering</option>
                <option value="Item-Item CF">Item-Item Collaborative Filtering</option>
              </select>
            </div>

            <button
              type="submit"
              disabled={!selectedProduct || loading}
              className="submit-btn"
            >
              {loading ? 'Processing...' : 'Analyze & Recommend'}
            </button>
          </form>
        )}
      </div>

      {clusterId !== 'N/A' && (
        <div className="cluster-banner">
          <span>Assigned Cluster ID:</span>
          <strong>#{clusterId}</strong>
        </div>
      )}

      {loading && (
        <div className="loading-state">
          Computing recommendations using {modelChoice}...
        </div>
      )}

      {!loading && recommendations.length > 0 && (
        <div className="results-section">
          <h2 className="results-title">Recommended Products</h2>
          <div className="product-grid">
            {recommendations.map((item, idx) => (
              <div key={idx} className="product-card">
                <div>
                  <div className="product-index">Match #{idx + 1}</div>
                  <div className="product-id">{item.product_id}</div>
                </div>
                <div className="rating-badge">
                  <span>★</span>
                  <span>{item.rating} / 5.0</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;