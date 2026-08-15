import { useState } from 'react';
import './index.css';

function App() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleAnalyze = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:8000/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || 'Something went wrong');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header className="header">
        <h1>Fake News Detector</h1>
        <p>Analyze news articles using machine learning and NLP to detect misinformation.</p>
      </header>

      <main className="main-content">
        <div className="input-group">
          <label htmlFor="news-text">News Article Text</label>
          <textarea
            id="news-text"
            rows={5}
            placeholder="Paste the news article text here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            disabled={loading}
          ></textarea>
        </div>

        <button 
          className="analyze-btn" 
          onClick={handleAnalyze} 
          disabled={loading || !text.trim()}
        >
          {loading ? 'Analyzing...' : 'Analyze Article'}
        </button>

        {error && (
          <div className="error-message">
            <strong>Error:</strong> {error}
          </div>
        )}

        {result && (
          <div className={`result-card fade-in ${result.prediction === 'Fake News' ? 'fake' : 'real'}`}>
            <h2>Prediction: <span>{result.prediction}</span></h2>
            <div className="confidence-meter">
              <div className="confidence-label">
                Confidence: {(result.confidence * 100).toFixed(2)}%
              </div>
              <div className="confidence-bar-bg">
                <div 
                  className="confidence-bar-fill" 
                  style={{ width: `${result.confidence * 100}%` }}
                ></div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
