const $ = (id) => document.getElementById(id)
const icons = {
  folder: 'M2 18V4h7l3 3h8v3M2 19l3-9h17l-3 9Z',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  code: 'm7 6-5 6 5 6m10-12 5 6-5 6M14 4l-4 16',
  external: 'M6 18 18 6M7 6h11v11',
  info: 'M12 21a9 9 0 1 1 0-18 9 9 0 0 1 0 18M12 11v5m0-9v.5',
  copy: 'M8 8h12v13H8zM4 16V3h12',
  play: 'M6 3v18l14-9Z',
  person: 'M12 6a2 2 0 1 0 0-4 2 2 0 1 0 0 4ZM3 8h18m-9 0v6m-5 8 5-8 5 8',
  reset: 'M4 11a8 8 0 1 1 2 7M4 4v7h7',
  close: 'M5 5l14 14M19 5 5 19',
}
const icon = (id) => '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + icons[id] + '"/></svg>'
document.querySelectorAll('[data-icon]').forEach((b) => b.insertAdjacentHTML('afterbegin', icon(b.dataset.icon)))
document.querySelectorAll('dialog').forEach((d) => {
  d.querySelectorAll('[data-close]').forEach((b) => (b.onclick = () => d.close()))
  d.onclick = (e) => {
    if (e.target === d && !d.matches(':hover')) d.close()
  }
})
$('guide').onclick = () => $('info').showModal()
$('api').onclick = () => $('apiBox').showModal()
const press = (id, v) => $(id).setAttribute('aria-pressed', v)
function apiCode(py = false) {
  press('python', py)
  press('curl', !py)
  const url = new URL('./rig', location.href).href
  $('code').textContent = py
    ? `import requests

with open("model.glb", "rb") as f:
    r = requests.post(
        "${url}",
        files={"file": f},
        data={"t_pose": "true"},
    )
r.raise_for_status()
with open("rigged.glb", "wb") as f:
    f.write(r.content)`
    : `curl -f ${url} \\
  -F "file=@model.glb" \\
  -F "t_pose=true" \\
  -o rigged.glb`
}
apiCode()
$('curl').onclick = () => apiCode()
$('python').onclick = () => apiCode(true)
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('code').textContent)
  } catch {
    const range = document.createRange()
    range.selectNodeContents($('code'))
    window.getSelection().removeAllRanges()
    window.getSelection().addRange(range)
    return
  }
  $('copy').textContent = 'Copied'
  setTimeout(() => ($('copy').innerHTML = icon('copy') + 'Copy'), 1300)
}
let pending,
  busy = false,
  download,
  dispose,
  messageTimer
function message(text) {
  clearTimeout(messageTimer)
  $('message').textContent = text
  messageTimer = setTimeout(() => ($('message').textContent = ''), 6000)
}
function choose(file) {
  if (!file || busy) return
  if (!/\.(glb|zip)$/i.test(file.name)) return message('Choose a GLB or ZIP file.')
  if (file.size > 100 * 1024 * 1024) return message('Choose a file up to 100 MiB.')
  pending = file
  $('filename').textContent = file.name + ' · ' + (file.size / 1048576).toFixed(1) + ' MiB'
  $('confirm').showModal()
}
$('choose').onclick = $('open').onclick = () => $('file').click()
$('brand').onclick = () => location.reload()
$('file').onchange = (e) => {
  choose(e.target.files[0])
  e.target.value = ''
}
window.ondragover = (e) => {
  e.preventDefault()
  if (!busy) $('drop').hidden = false
}
window.ondragleave = (e) => {
  if (!e.relatedTarget) $('drop').hidden = true
}
window.ondrop = (e) => {
  e.preventDefault()
  $('drop').hidden = true
  choose(e.dataTransfer.files[0])
}
$('submit').onclick = () => {
  const file = pending
  $('confirm').close()
  rig(file, $('pose').checked)
}
$('confirm').onclose = () => (pending = null)
$('example').onclick = () => rig()

async function upload(file, correct) {
  const body = new FormData()
  body.append('file', file)
  body.append('t_pose', correct)
  const response = await fetch('./rig', { method: 'POST', body })
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw Error(typeof error?.detail === 'string' ? error.detail : 'Rigging failed. Check the model and try again.')
  }
  return response.blob()
}

async function example() {
  const response = await fetch('./example-rigged.glb')
  if (!response.ok) throw Error('Could not load the example character.')
  return response.blob()
}

async function rig(file, correct = true) {
  if (busy) return
  busy = true
  $('choose').disabled = $('open').disabled = $('example').disabled = true
  $('status').hidden = false
  $('status').textContent = file ? 'Rigging character…' : 'Opening example…'
  message('')
  try {
    const name = file?.name ?? 'Alex.glb'
    const result = file ? await upload(file, correct) : await example()
    $('status').textContent = 'Opening viewer…'
    if (download) URL.revokeObjectURL(download)
    download = URL.createObjectURL(result)
    $('download').href = download
    $('download').download = name.replace(/\.[^.]+$/, '-rigged.glb')
    $('download').hidden = false
    $('name').textContent = name
    $('brand').disabled = false
    $('credit').hidden = Boolean(file)
    dispose?.()
    dispose = null
    $('tools').hidden = $('meta').hidden = $('inspect').hidden = true
    try {
      const { show } = await import('./viewer.js')
      dispose = await show(result, file, message)
      $('empty').hidden = $('guide').hidden = true
      $('stage').hidden = $('tools').hidden = $('meta').hidden = false
      document.body.classList.add('viewer')
    } catch (error) {
      console.error(error)
      $('empty').hidden = $('guide').hidden = false
      $('stage').hidden = true
      document.body.classList.remove('viewer')
      message('The viewer could not load. Download the rigged GLB above.')
    }
  } catch (error) {
    message(error.message)
  } finally {
    busy = false
    $('open').hidden = $('stage').hidden
    $('choose').disabled = $('open').disabled = $('example').disabled = false
    $('status').hidden = true
  }
}
