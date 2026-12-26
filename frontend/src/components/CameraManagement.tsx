import { useEffect, useState } from "react";
import type { CameraOut } from "../types";
import type { ApiSettings } from "../api";

export function CameraManagement({ settings }: { settings: ApiSettings }) {
  const [cameras, setCameras] = useState<CameraOut[]>([]);
  const [newCameraId, setNewCameraId] = useState("");
  const [newCameraName, setNewCameraName] = useState("");
  const [showNewCamera, setShowNewCamera] = useState(false);
  const [showError, setShowError] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string>("");

  // Load cameras on mount
  useEffect(() => {
    loadCameras();
  }, [settings]);

  async function loadCameras() {
    try {
      const result = await fetch(`${settings.baseUrl}/api/v1/cameras`, {
        method: "GET",
        headers: headers(settings),
      });
      if (result.ok) {
        const data = await result.json();
        setCameras(data);
      } else {
        setErrorMessage("Failed to load cameras");
        setShowError(true);
      }
    } catch (e) {
      setErrorMessage("Failed to load cameras: " + (e instanceof Error ? e.message : String(e)));
      setShowError(true);
    }
  }

  function headers(settings: ApiSettings) {
    const h: Record<string, string> = {};
    if (settings.apiKey) h["Authorization"] = `Bearer ${settings.apiKey}`;
    h["Content-Type"] = "application/json";
    return h;
  }

  async function createCamera() {
    if (!newCameraId || !newCameraName) return;
    try {
      const body: { id: string; name: string; enabled: boolean; source: string | null } = {
        id: newCameraId,
        name: newCameraName,
        enabled: true,
        source: null,
      };
      await fetch(`${settings.baseUrl}/api/v1/cameras`, {
        method: "POST",
        headers: headers(settings),
        body: JSON.stringify(body),
      });
      setNewCameraId("");
      setNewCameraName("");
      setShowNewCamera(false);
      loadCameras();
    } catch (e) {
      setErrorMessage("Failed to create camera: " + (e instanceof Error ? e.message : String(e)));
      setShowError(true);
    }
  }

  return (
    <div className="camera-mgmt">
      <h2>Camera Registry</h2>

      {/* New Camera Form */}
      {showError && (
        <div className="banner error" role="alert">
          {errorMessage}
          <button type="button" className="link" onClick={() => setShowError(false)}>Close</button>
        </div>
      )}

      <div className="form-row">
        <input
          value={newCameraId}
          onChange={(e) => setNewCameraId(e.target.value)}
          placeholder="Camera ID (slug)"
          disabled={showNewCamera}
          aria-label="Camera ID"
        />
        <input
          value={newCameraName}
          onChange={(e) => setNewCameraName(e.target.value)}
          placeholder="Camera name"
          disabled={showNewCamera}
          aria-label="Camera name"
        />
        <button
          onClick={() => setShowNewCamera(true)}
          disabled={!newCameraId || !newCameraName}
          className="btn"
        >
          {showNewCamera ? "Create" : "Add camera"}
        </button>
      </div>

      {showNewCamera && (
        <div>
          <p>Enter camera ID and name, then click "Create". The ID must be URL-safe (letters, digits, _-,).</p>
          <button onClick={createCamera} className="btn btn--primary">Create Camera</button>
          <button onClick={() => setShowNewCamera(false)} className="btn btn--quiet">Cancel</button>
        </div>
      )}

      {/* Cameras List */}
      <div className="cameras-list">
        <h3>Registered Cameras ({cameras.length})</h3>
        {cameras.length === 0 && <p className="muted">No cameras registered yet.</p>}

        {cameras.map((cam) => (
          <div key={cam.id} className="camera-card">
            <div className="camera-info">
              <span className="camera-id">ID: {cam.id}</span>
              <span className="camera-name">{cam.name}</span>
            </div>
            <div className="camera-actions">
              <button
                className="btn btn--small btn--link"
                aria-label="View camera details"
              >
                Details
              </button>
              {cam.source ? (
                <span className="camera-source">Source: {cam.source}</span>
              ) : (
                <span className="camera-source-muted">No live source</span>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}