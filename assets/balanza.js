const RAD = Math.PI / 180, BRAZO = 187;
const DIBUJO = `
<svg viewBox="0 0 520 330" role="img">
  <path class="neon" d="M260 52V292 M196 306H324 M222 292H298"/>
  <path class="neon viga" stroke-width="6"/>
  <g class="lado paga"><path class="hilo" d="M0 0L-70 135 M0 0L70 135"/><path class="neon" d="M-86 135H86C80 153 45 162 0 162S-80 153 -86 135Z"/><text class="cifra" y="92"></text><text y="121">paga</text></g>
  <g class="lado nopaga"><path class="hilo" d="M0 0L-70 135 M0 0L70 135"/><path class="rosa" d="M-86 135H86C80 153 45 162 0 162S-80 153 -86 135Z"/><text class="cifra no" y="92"></text><text y="121">no paga</text></g>
  <circle class="neon" cx="260" cy="52" r="12" style="fill: #10131C"/>
</svg>
<div class="abajo"><div aria-live="polite"><div class="veredicto"></div><p class="porque"></p></div><div><p class="que"></p><div class="monto"></div></div></div>`;

function inclinar(raiz, riesgo) {
  // 50% queda a nivel; de ahí en fuera se inclina hasta 16 grados.
  const a = Math.max(-16, Math.min(16, (riesgo - .5) * 48)) * RAD;
  const dx = BRAZO * Math.cos(a), dy = BRAZO * Math.sin(a);
  raiz.querySelector('.viga').setAttribute('d', `M${260 - dx} ${52 - dy}L${260 + dx} ${52 + dy}`);
  raiz.querySelector('.paga').setAttribute('transform', `translate(${260 - dx} ${52 - dy})`);
  raiz.querySelector('.nopaga').setAttribute('transform', `translate(${260 + dx} ${52 + dy})`);
  const no = Math.round(riesgo * 100);
  raiz.querySelector('.cifra:not(.no)').textContent = `${100 - no}%`;
  raiz.querySelector('.cifra.no').textContent = `${no}%`;
}

export default function ({ data, parentElement }) {
  const raiz = parentElement.querySelector('.balanza'), { riesgo, alto, monto } = data;
  if (!raiz.firstElementChild) { raiz.innerHTML = DIBUJO; raiz.ahora = .5; }
  const pct = `${(riesgo * 100).toFixed(1)}%`, uno = (s) => raiz.querySelector(s);
  uno('svg').setAttribute('aria-label', `Balanza: ${pct} de riesgo de que no pague`);
  uno('.veredicto').textContent = alto ? 'Riesgo alto' : 'Riesgo bajo';
  uno('.veredicto').style.color = alto ? '#FF7A8F' : '#B7F542';
  uno('.porque').textContent = `El modelo ve ${pct} de riesgo de que no pague. Arriba de 50% lo marca como alto.`;
  uno('.que').textContent = alto ? 'Crédito sugerido, con restricciones' : 'Crédito asignado';
  uno('.monto').textContent = monto;

  cancelAnimationFrame(raiz.cuadro);
  const desde = raiz.ahora, inicio = performance.now();
  const dura = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 900;
  const paso = (t) => {
    const k = dura ? Math.min(1, Math.max(0, (t - inicio) / dura)) : 1;
    // Llega con un pequeño rebote, como una balanza de verdad.
    const avance = k === 1 ? 1 : 1 - Math.exp(-5 * k) * Math.cos(9 * k);
    raiz.ahora = desde + (riesgo - desde) * avance;
    inclinar(raiz, Math.max(0, Math.min(1, raiz.ahora)));
    if (k < 1) raiz.cuadro = requestAnimationFrame(paso);
  };
  paso(inicio);
  return () => cancelAnimationFrame(raiz.cuadro);
}
