declare global {
  namespace App {}

  // Recorder hook installed by ``Manifold.svelte`` and read by
  // ``src/cli/record.py`` to drive deterministic-FPS screenshot loops.
  interface Window {
    __manifold?: {
      getAzimuth: () => number;
      setAzimuth: (theta: number) => void;
    };
  }
}

export {};
