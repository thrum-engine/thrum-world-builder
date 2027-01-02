// The zoom gesture changes the visible rectangle. OrbitControls must keep
// the solved radius, including for a long lens or a close detail crop.
export function frameSculpt(controls, target, direction, distance, width, height) {
  const camera = controls.object;
  controls.target.copy(target);
  controls.minDistance = controls.maxDistance = distance;
  camera.position.copy(target).addScaledVector(direction, distance);
  camera.far = Math.max(camera.far, 2 * distance);
  camera.zoom = 1;
  if (camera.isOrthographicCamera) {
    camera.left = -width / 2;
    camera.right = width / 2;
    camera.top = height / 2;
    camera.bottom = -height / 2;
  } else {
    camera.aspect = width / height;
    camera.fov = 360 / Math.PI * Math.atan2(height / 2, distance);
  }
  camera.updateProjectionMatrix();
  controls.update();
}

// Keep the viewing direction when leaving an actor's portrait. The body
// angles have solved cameras and no photography in the inspector.
export function bodyView(manifest, current) {
  if (!manifest?.actor || !manifest.views[current]?.channels?.photo) return current;
  const azimuth = manifest.views[current].camera.azimuth_deg;
  let best = current;
  let agreement = -Infinity;
  for (const [i, view] of manifest.views.entries()) {
    if (view.channels?.photo || !view.camera) continue;
    const score = Math.cos((view.camera.azimuth_deg - azimuth) * Math.PI / 180);
    if (score > agreement) {
      best = i;
      agreement = score;
    }
  }
  return best;
}
