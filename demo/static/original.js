import { LoadingManager } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

// Load the input locally only when comparing poses. Never fetch URLs from an uploaded model.
export async function originalModel(file, render) {
  if (!file) return (await new GLTFLoader().loadAsync('./example.glb')).scene
  const data = await file.arrayBuffer()
  const manager = new LoadingManager()
  if (file.name.toLowerCase().endsWith('.glb')) {
    manager.setURLModifier((url) => {
      if (!/^(blob:|data:)/.test(url)) throw Error('External asset')
      return url
    })
    return (await new GLTFLoader(manager).parseAsync(data, '')).scene
  }
  const [{ unzipSync, strFromU8 }, { OBJLoader }, { MTLLoader }] = await Promise.all([
    import('three/addons/libs/fflate.module.js'),
    import('three/addons/loaders/OBJLoader.js'),
    import('three/addons/loaders/MTLLoader.js'),
  ])
  const entries = unzipSync(new Uint8Array(data), {
    filter: (e) => /\.(obj|mtl|png|jpe?g|bmp|webp|tga)$/i.test(e.name) && !/(^|\/)(__MACOSX\/|\._)/.test(e.name),
  })
  const files = new Map()
  const path = (name) => new URL(name.replaceAll('\\', '/'), 'https://local/').pathname
  for (const [name, bytes] of Object.entries(entries)) files.set(path(name), bytes)
  const urls = []
  manager.setURLModifier((name) => {
    const bytes = files.get(path(name))
    if (!bytes) throw Error('Missing texture')
    const url = URL.createObjectURL(new Blob([bytes]))
    urls.push(url)
    return url
  })
  manager.onLoad = () => {
    urls.forEach((url) => URL.revokeObjectURL(url))
    render()
  }
  const obj = new OBJLoader(manager)
  const model = [...files.keys()].find((n) => /\.obj$/i.test(n))
  const source = strFromU8(files.get(model))
  const library = source.match(/^\s*mtllib\s+(.+)$/im)?.[1].trim()
  const directory = (name) => name.slice(0, name.lastIndexOf('/') + 1)
  if (library) {
    const mtl = path(directory(model) + library)
    if (files.has(mtl)) obj.setMaterials(new MTLLoader(manager).parse(strFromU8(files.get(mtl)), directory(mtl)))
  }
  return obj.parse(source)
}
