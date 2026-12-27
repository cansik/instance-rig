import * as T from 'three'

const $ = (id) => document.getElementById(id)
const palette = {
  Hips: 0xff8763,
  Spine: 0x975fe0,
  Spine1: 0x669fff,
  Spine2: 0x40d9ca,
  Neck: 0xffae46,
  Head: 0xffdf7a,
  Shoulder: 0xf980bb,
  Arm: 0x7988fa,
  ForeArm: 0x5fddb4,
  Hand: 0xf5ce56,
  UpLeg: 0x47c0ef,
  Leg: 0xac7eea,
  Foot: 0xf879a0,
  ToeBase: 0xffd357,
}

function influences(mesh, vertex, fn) {
  const { skinIndex, skinWeight } = mesh.geometry.attributes
  for (let j = 0; j < 4; j++) {
    const w = skinWeight.getComponent(vertex, j)
    if (w > 0) fn(skinIndex.getComponent(vertex, j), w)
  }
}

// Use the interpolated weight as a texture coordinate so low influences remain visible between vertices.
function heatmap() {
  const colors = ['232862', '245df2', '12ccec', '48ec89', 'ffdf42', 'ff792e', 'f22c43']
  $('scale').querySelector('div').style.background =
    'linear-gradient(to right,' + colors.map((c) => '#' + c).join(',') + ')'
  const pixels = new Uint8Array(
    colors.flatMap((hex) => {
      const color = parseInt(hex, 16)
      return [color >> 16, (color >> 8) & 255, color & 255, 255]
    }),
  )
  const map = new T.DataTexture(pixels, colors.length, 1)
  map.colorSpace = T.SRGBColorSpace
  map.magFilter = map.minFilter = T.LinearFilter
  map.channel = 1
  map.repeat.x = (colors.length - 1) / colors.length
  map.offset.x = 0.5 / colors.length
  map.needsUpdate = true
  return new T.MeshBasicMaterial({ map, side: T.DoubleSide })
}

export function weightInspector(meshes, bones, camera, canvas, render) {
  const labels = bones.map((b) =>
    b.name
      .replace('UpLeg', 'Thigh')
      .replace('ForeArm', 'Forearm')
      .replace('ToeBase', 'Toes')
      .replace(/(Left|Right)Leg/, '$1Shin')
      .replace(/([a-z])([A-Z0-9])/g, '$1 $2'),
  )
  const list = $('bone')
  list.length = 1
  labels.forEach((label, i) => list.add(new Option(label, i)))
  const paletteColors = bones.map((b) => new T.Color(palette[b.name.replace(/^(Left|Right)/, '')]))
  const overview = new T.MeshStandardMaterial({ vertexColors: true, roughness: 1, side: T.DoubleSide })
  const heat = heatmap()
  const original = meshes.map((m) => ({ material: m.material, color: m.geometry.attributes.color }))
  let selected = -1
  function paint(mesh, index) {
    const g = mesh.geometry,
      n = g.attributes.position.count
    if (index < 0) {
      if (!g.attributes.blend) {
        const blend = new T.BufferAttribute(new Float32Array(n * 3), 3)
        const color = new T.Color()
        for (let i = 0; i < n; i++) {
          color.setRGB(0, 0, 0)
          influences(mesh, i, (k, w) => {
            const c = paletteColors[k]
            color.r += w * c.r
            color.g += w * c.g
            color.b += w * c.b
          })
          blend.setXYZ(i, color.r, color.g, color.b)
        }
        g.setAttribute('blend', blend)
      }
      g.setAttribute('color', g.attributes.blend)
      mesh.material = overview
    } else {
      if (!g.attributes.uv1) g.setAttribute('uv1', new T.BufferAttribute(new Float32Array(n * 2), 2))
      const uv = g.attributes.uv1
      uv.array.fill(0)
      for (let i = 0; i < n; i++)
        influences(mesh, i, (k, w) => {
          if (k === index) uv.array[2 * i] += w
        })
      uv.needsUpdate = true
      mesh.material = heat
    }
  }
  function clear() {
    $('value').value = ''
    $('hint').textContent = selected < 0 ? 'Click the mesh to isolate a bone' : 'Click empty space for all bones'
  }
  function inspect(index) {
    selected = index
    list.value = String(index)
    $('scale').hidden = index < 0
    clear()
    for (const mesh of meshes) paint(mesh, index)
    render()
  }
  list.onchange = () => inspect(Number(list.value))
  const ray = new T.Raycaster(),
    mouse = new T.Vector2()
  function sample(e, click) {
    if ($('inspect').hidden) return
    mouse.set((e.clientX / innerWidth) * 2 - 1, 1 - (e.clientY / innerHeight) * 2)
    ray.setFromCamera(mouse, camera)
    const hit = ray.intersectObjects(meshes, false)[0]
    if (!hit) {
      if (click && selected >= 0) inspect(-1)
      clear()
      return
    }
    const values = new Float32Array(bones.length)
    const { a, b, c } = hit.face
    const vertices = [a, b, c]
    vertices.forEach((id, j) => {
      const factor = hit.barycoord.getComponent(j)
      influences(hit.object, id, (k, w) => (values[k] += factor * w))
    })
    const dominant = values.indexOf(Math.max(...values))
    if (click) inspect(dominant)
    const k = selected < 0 ? dominant : selected
    $('value').value = (values[k] * 100).toFixed(1) + '%'
    if (selected < 0) $('hint').textContent = labels[k] + ' · Click to isolate'
  }
  let press,
    hover,
    last = 0
  canvas.onpointerdown = (e) => {
    press = [e.clientX, e.clientY]
  }
  canvas.onpointerup = (e) => {
    if (press && e.button === 0 && Math.hypot(e.clientX - press[0], e.clientY - press[1]) < 4) sample(e, true)
    press = null
  }
  canvas.onpointermove = (e) => {
    hover = e
    if (!e.buttons) sample(e, false)
  }
  canvas.onpointerleave = () => {
    hover = null
    clear()
  }
  return {
    setVisible(visible) {
      $('inspect').hidden = !visible
      if (visible) inspect(selected)
      else
        meshes.forEach((mesh, i) => {
          mesh.material = original[i].material
          if (original[i].color) mesh.geometry.setAttribute('color', original[i].color)
          else mesh.geometry.deleteAttribute('color')
        })
    },
    update(now) {
      if (hover && !hover.buttons && now - last > 100) {
        sample(hover, false)
        last = now
      }
    },
    dispose() {
      this.setVisible(false)
      heat.map.dispose()
      heat.dispose()
      overview.dispose()
    },
  }
}
