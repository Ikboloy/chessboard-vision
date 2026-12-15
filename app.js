const {createElement:h,useState,useRef,useEffect}=React;
const sample=[[314,233],[552,187],[739,268],[453,344]];

// Map the unit square to a convex image quadrilateral.
function projection(points){
  const [[a,b],[c,d],[e,f],[g,k]]=points;
  const det=(c-e)*(k-f)-(g-e)*(d-f);
  const u=((a-c+e-g)*(k-f)-(b-d+f-k)*(g-e))/det;
  const v=((c-e)*(b-d+f-k)-(d-f)*(a-c+e-g))/det;
  return (x,y)=>[
    (a+(c-a+u*c)*x+(g-a+v*g)*y)/(1+u*x+v*y),
    (b+(d-b+u*d)*x+(k-b+v*k)*y)/(1+u*x+v*y)
  ];
}
function predict(img,points,[W,B,[V],[bias]]){
  const map=projection(points);
  const dot=(a,b)=>a.reduce((s,t,i)=>s+t*b[i],0);
  function std(a){
    const mean=a.reduce((s,x)=>s+x,0)/a.length;
    return Math.sqrt(a.reduce((s,x)=>s+(x-mean)**2,0)/a.length)/32;
  }
  return Array.from({length:64},(_,i)=>{
    const blocks=Array.from({length:16},()=>[]);
    for(let y=0;y<16;y++)for(let x=0;x<16;x++){
      const [p,q]=map((i%8+(x+.5)/16)/8,((i>>3)+(y+.5)/16)/8);
      const j=4*(Math.floor(q)*img.width+Math.floor(p));
      const [r,g,b]=img.data.subarray(j,j+3);
      blocks[(y>>2)*4+(x>>2)].push(.299*r+.587*g+.114*b);
    }
    const features=[std(blocks.flat()),...blocks.map(std)];
    return +(dot(V,W.map((w,j)=>Math.max(0,dot(w,features)+B[j])))+bias>0);
  });
}
function App({weights}){
  const canvas=useRef(), [photo,setPhoto]=useState(null), [points,setPoints]=useState([]);
  const [cells,setCells]=useState([]),[error,setError]=useState('');
  const [piece,setPiece]=useState(''), start=useRef(null), request=useRef(0);
  function resetPiece(){
    request.current++; start.current=null; setPiece('');
  }
  async function load(file){
    resetPiece();
    try{
      const bitmap=await createImageBitmap(file||await (await fetch('sample.jpg')).blob());
      setPhoto(bitmap);setPoints(file?[]:sample);setError('');
    }catch{setError('Cannot read image. Try a JPEG or PNG.')}
  }
  useEffect(()=>{load()},[]);
  useEffect(()=>{
    if(!photo)return;
    const el=canvas.current,ctx=el.getContext('2d');
    el.width=photo.width;el.height=photo.height;ctx.drawImage(photo,0,0);
    setCells([]);
    if(points.length===4){
      const valid=points.every(([x,y],i)=>{
        const [a,b]=points[(i+1)%4],[c,d]=points[(i+2)%4];
        return (a-x)*(d-y)>(b-y)*(c-x);
      });
      if(valid)setCells(predict(ctx.getImageData(0,0,el.width,el.height),points,weights));
    }
    ctx.strokeStyle='#48ffad';ctx.lineWidth=el.width/300;ctx.beginPath();
    points.forEach(([x,y])=>ctx.lineTo(x,y));
    if(points.length===4)ctx.closePath();
    ctx.stroke();
    for(const [x,y] of points)ctx.strokeRect(x-4,y-4,8,8);
  },[photo,points]);
  function click(e){
    if(!photo)return;
    const rect=canvas.current.getBoundingClientRect();
    if(points.length===4){
      const x=Math.floor((e.clientX-rect.left)*photo.width/rect.width);
      const y=Math.floor((e.clientY-rect.top)*photo.height/rect.height);
      if(!start.current){
        request.current++;
        start.current=[x,y];setPiece('Click bottom right of the same piece.');return;
      }
      const [a,b]=start.current;
      start.current=null;
      if(x<=a||y<=b){setPiece('Invalid box. Start again at top left.');return;}
      const id=++request.current;
      const crop=document.createElement('canvas');
      crop.width=x-a;crop.height=y-b;
      crop.getContext('2d').drawImage(photo,-a,-b);
      setPiece('Classifying…');
      crop.toBlob(async body=>{
        try{
          const res=await fetch('/piece',{method:'POST',body});
          if(!res.ok)throw Error();
          const label=await res.text();
          if(id===request.current)setPiece('Prediction: '+label);
        }catch{
          if(id===request.current)setPiece('Use python pieces.py serve and try a smaller crop.');
        }
      });
      return;
    }
    setPoints([...points,[(e.clientX-rect.left)*photo.width/rect.width,(e.clientY-rect.top)*photo.height/rect.height]]);
  }
  return h(React.Fragment,null,
    h('small',null,'VISION LAB   /   LOCAL INFERENCE'),
    h('h1',null,'Chessboard Vision'),
    h('p',null,'Upload a photo and mark the playing area clockwise from top left. Photos stay in this browser.'),
    h('input',{type:'file',accept:'image/*',onChange:e=>e.target.files[0]&&load(e.target.files[0])}),
    h('button',{onClick:()=>{resetPiece();setPoints([])}},'Reset corners'),
    h('p',{role:'alert'},error),
    h('section',null,h('div',null,h('canvas',{ref:canvas,onClick:click}),
      h('p',null,['Mark top left','Mark top right','Mark bottom right','Mark bottom left',cells.length?'Identify one piece: click its top left, then bottom right.':'Invalid corners. Reset and retry.'][points.length]),h('strong',{role:'status'},piece)),
    cells.length>0&&h('div',null,
      h('article',null,cells.map((v,i)=>h('button',{key:i,'aria-label':'Square '+(i+1),'aria-pressed':!!v,
        style:{background:(i+(i>>3))%2?'#83aa9f':'#efebd8'},
        onClick:()=>setCells(cells.map((n,j)=>i===j?1-n:n))},v?'●':''))),
      h('p',null,cells.reduce((a,b)=>a+b,0)+' occupied · Click squares to correct.'),
      h('p',null,'Synthetic training only. Check every prediction.'),
      h('a',{download:'labels.json',href:'data:application/json,'+encodeURIComponent(JSON.stringify({width:photo.width,height:photo.height,points,occupied:cells}))},'Export JSON'))));
}
fetch('weights.json').then(r=>r.json()).then(weights=>ReactDOM.createRoot(document.querySelector('main')).render(h(App,{weights})))
.catch(()=>document.querySelector('main').textContent='Model unavailable. Check weights.json and use a local HTTP server.');
