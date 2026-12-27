import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { weightInspector } from './weights.js'
import { originalModel } from './original.js'
const $ = (id) => document.getElementById(id)
export async function show(result, file, message) {
  const loader = new GLTFLoader()
  const { scene: model } = await loader.parseAsync(await result.arrayBuffer(), '')
  const meshes = []
  model.traverse((o) => {
    if (o.isSkinnedMesh) meshes.push(o)
  })
  const bones = meshes[0].skeleton.bones
  const count = meshes.reduce((n, m) => n + m.geometry.attributes.position.count, 0)
  $('meta').textContent = count.toLocaleString('en-US') + ' vertices · ' + bones.length + ' joints'
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(2, devicePixelRatio))
  $('stage').append(renderer.domElement)
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 100)
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.minZoom = 0.4
  controls.maxZoom = 8
  const box = new T.Box3().setFromObject(model, true),
    size = box.getSize(new T.Vector3()),
    center = box.getCenter(new T.Vector3())
  const key = new T.DirectionalLight(0xfffaf3, 2.2)
  key.position.set(3, 5, 5)
  const rim = new T.DirectionalLight(0xd0e4ff, 1.8)
  rim.position.set(-3, 4, -3)
  scene.add(key, rim, new T.HemisphereLight(0xffffff, 0xb7bfcb, 1.8), model)

  // Allow the limbs to move beyond the rest-pose bounds when picking and drawing.
  for (const m of meshes) m.boundingSphere = new T.Sphere(center.clone(), size.length())
  const scale = size.y / 1.8
  camera.far = 100 * scale
  camera.near = 0.01 * scale
  let original,
    disposed = false
  const overlays = new T.Group()
  scene.add(overlays)
  const joints = [],
    edges = []
  const dot = new T.SphereGeometry(0.009 * scale, 18, 12)
  const mat = new T.MeshBasicMaterial({ color: 0xe7fff9, depthTest: false, depthWrite: false })
  const bar = new T.CylinderGeometry(0.0033 * scale, 0.0033 * scale, 1, 8)
  const link = new T.MeshBasicMaterial({ color: 0x47edcc, depthTest: false, depthWrite: false })
  const up = new T.Vector3(0, 1, 0)
  bones.forEach((b) => {
    const m = new T.Mesh(dot, mat)
    m.renderOrder = 4
    overlays.add(m)
    joints.push([b, m])
    if (!b.parent.isBone) return
    const l = new T.Mesh(bar, link)
    l.renderOrder = 3
    overlays.add(l)
    edges.push([b, l])
  })
  function reset() {
    controls.target.copy(center)
    camera.position.copy(center).add(new T.Vector3(0, 0, 5 * scale))
    camera.zoom = 1
    camera.updateProjectionMatrix()
    controls.update()
  }
  function resize() {
    const w = innerWidth,
      h = innerHeight,
      half = Math.max((size.y * h) / Math.max(180, h - 162), (size.x * h) / (w * 0.88)) * 0.5
    Object.assign(camera, { top: half, bottom: -half, left: (-half * w) / h, right: (half * w) / h })
    camera.updateProjectionMatrix()
    renderer.setSize(w, h)
    render()
  }
  const a = new T.Vector3(),
    b = new T.Vector3(),
    dir = new T.Vector3()
  function render() {
    if (disposed) return
    if (overlays.visible) {
      model.updateMatrixWorld(true)
      for (const [bone, m] of joints) bone.getWorldPosition(m.position)
      for (const [bone, l] of edges) {
        bone.getWorldPosition(a)
        bone.parent.getWorldPosition(b)
        dir.subVectors(a, b)
        l.position.lerpVectors(a, b, 0.5)
        l.scale.y = dir.length()
        l.quaternion.setFromUnitVectors(up, dir.normalize())
      }
    }
    renderer.render(scene, camera)
  }
  const weights = weightInspector(meshes, bones, camera, renderer.domElement, render)
  const mixer = new T.AnimationMixer(model)
  let walk,
    frame,
    last,
    overlay = true
  async function loadWalk() {
    const { animations, scene: reference } = await loader.loadAsync('./walk.glb')
    if (disposed) return
    const clip = animations[0]
    // The animation and all instance-rig exports share the same named local joint frames.
    // Scale the in-place root motion to the character's height and anchor it to its own hips.
    const referenceHips = reference.getObjectByName('Hips').position
    const hips = model.getObjectByName('Hips').position
    const positions = clip.tracks.find((t) => t.name === 'Hips.position').values
    const offset = new T.Vector3()
    for (let i = 0; i < positions.length; i += 3) {
      offset.fromArray(positions, i).sub(referenceHips).multiplyScalar(scale).add(hips).toArray(positions, i)
    }
    walk = mixer.clipAction(clip)
  }
  function animate(now) {
    mixer.update(Math.min(0.1, (now - last) / 1000))
    last = now
    $('time').value = (walk.time / walk.getClip().duration) * 1000
    render()
    weights.update(now)
    frame = requestAnimationFrame(animate)
  }
  function playback(run, active = true) {
    cancelAnimationFrame(frame)
    const label = run ? 'Pause' : active ? 'Resume' : 'Walk'
    $('play')
      .querySelector('path')
      .setAttribute('d', run ? 'M8 4v16M16 4v16' : 'M6 3v18l14-9Z')
    $('play').querySelector('span').textContent = label
    $('play').title = label
    $('play').setAttribute('aria-label', label)
    $('transport').hidden = !active
    $('motion').classList.toggle('active', active)
    if (run) {
      walk.play()
      last = performance.now()
      frame = requestAnimationFrame(animate)
    } else {
      frame = null
      if (!active) {
        walk?.stop()
        render()
      }
    }
  }
  function select(next) {
    const rig = next !== 'original'
    if (!rig) playback(false, false)
    model.visible = rig
    if (original) original.visible = !rig
    overlays.visible = rig && overlay
    $('skeleton').disabled = $('play').disabled = !rig
    for (const name of ['original', 'rigged', 'weights']) $(name).setAttribute('aria-pressed', next === name)
    $('skeleton').setAttribute('aria-pressed', overlays.visible)
    weights.setVisible(next === 'weights')
    render()
  }
  $('original').disabled = false
  $('original').onclick = async () => {
    if (!original) {
      $('original').disabled = true
      try {
        original = await originalModel(file, render)
        if (disposed) return
        scene.add(original)
      } catch (error) {
        console.warn(error)
        message('Could not preview the original file.')
        return
      } finally {
        if (!disposed) $('original').disabled = false
      }
    }
    select('original')
  }
  $('rigged').onclick = () => select('rigged')
  $('weights').onclick = () => select('weights')
  $('play').onclick = async () => {
    if (!walk) {
      $('play').disabled = true
      try {
        await loadWalk()
      } catch (error) {
        message('Could not load the walk cycle.')
        return
      } finally {
        if (!disposed) $('play').disabled = !model.visible
      }
      if (disposed || !model.visible) return
    }
    playback(!frame)
  }
  $('stop').onclick = () => playback(false, false)
  $('time').oninput = (e) => {
    playback(false)
    mixer.setTime((Number(e.target.value) / 1000) * walk.getClip().duration)
    render()
  }
  $('skeleton').onclick = () => {
    overlay = !overlay
    overlays.visible = overlay
    $('skeleton').setAttribute('aria-pressed', overlay)
    render()
  }
  $('reset').onclick = () => {
    reset()
    render()
  }
  window.addEventListener('resize', resize)
  controls.addEventListener('change', render)
  reset()
  resize()
  playback(false, false)
  select('rigged')
  return () => {
    disposed = true
    cancelAnimationFrame(frame)
    window.removeEventListener('resize', resize)
    controls.dispose()
    weights.dispose()
    scene.traverse((o) => {
      o.geometry?.dispose()
      o.skeleton?.dispose()
      for (const material of [o.material].flat()) {
        if (!material) continue
        for (const value of Object.values(material))
          if (value?.isTexture) {
            value.image?.close?.()
            value.dispose()
          }
        material.dispose()
      }
    })
    renderer.dispose()
    renderer.domElement.remove()
  }
}
