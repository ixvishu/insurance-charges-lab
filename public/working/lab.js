'use strict';
const id=s=>document.getElementById(s);
const formats=new Map();
function fmt(v,d=2){
 if(!formats.has(d))formats.set(d,new Intl.NumberFormat('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}));
 return formats.get(d).format(v);
}
const cash=(v,d=2)=>(v<0?'−':'')+'$'+fmt(Math.abs(v),d);
const count=v=>fmt(v,0);
const trim=(v,d=5)=>String(+v.toFixed(d));
const cap=v=>typeof v==='string'?v[0].toUpperCase()+v.slice(1):v;
const eq=v=>'<div class="equation">'+v+'</div>';
const note=v=>'<div class="note">'+v+'</div>';
const more=(label,body)=>'<details><summary>'+label+'</summary>'+body+'</details>';
const stat=(label,v,desc='')=>'<div class="panel"><small>'+label+'</small><strong>'+v+'</strong>'+(desc?'<p>'+desc+'</p>':'')+'</div>';
const duo=(a,b)=>'<div class="duo">'+a+b+'</div>';
const options=(arr,sel=0)=>arr.map((v,i)=>'<option value="'+i+'" '+(sel===i?'selected':'')+'>'+v+'</option>').join('');
const range=(key,label,min,max,v,step=1)=>'<label>'+label+'<span class="range"><input type="range" id="'+key+'" min="'+min+'" max="'+max+'" value="'+v+'" step="'+step+'"><b id="'+key+'Val">'+v+'</b></span></label>';
function table(head,rows,active=-1,tall=false){
 return '<div class="scroll '+(tall?'tall':'')+'"><table><thead><tr>'+head.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(i===active?'on':'')+'">'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
const pages=[['data','Data & split'],['encoding','Encoding'],['linear','Linear model'],['tree','Decision tree'],['forest','Random forest'],['validation','Validation'],['errors','Test errors']];
const inputs=['age','sex','bmi','children','smoker','region'];
let stage=0, record=0, current, x, actual, timer=null, tick=null;
let splitStep=0, fold=0, metricModel=selected, forestN=100, treeIndex=0, exampleTree=model.tree, depth=3, leafMin=10;
const rowsForTree=i=>labData.draws[i].map(k=>train[k]);
function head(kicker,title,description){
 return '<div class="eyebrow">'+kicker+'</div><h2 id="stageTitle">'+title+'</h2><p>'+description+'</p>';
}
function setInputs(values){inputs.forEach((k,i)=>{id(k).value=cap(values[i])})}
function getInputs(){return [id('age').valueAsNumber,id('sex').value.toLowerCase(),id('bmi').valueAsNumber,+id('children').value,id('smoker').value.toLowerCase(),id('region').value.toLowerCase()]}
function loadCase(i){
 record=i; id('record').value=record;
 setInputs(labData.test[record].slice(1,7)); render();
}
function stopTrees(){if(tick!==null)clearInterval(tick);tick=null;if(id('growCount'))id('growCount').textContent='Add trees one by one'}
function stop(){clearInterval(timer);timer=null;id('play').textContent='Play walkthrough';id('pause').hidden=true}
function go(i,scroll=true,write=true){
 stage=i;
 if(write)history.replaceState(null,'','#'+pages[i][0]);
 id('steps').querySelectorAll('a').forEach((a,j)=>i===j?a.setAttribute('aria-current','step'):a.removeAttribute('aria-current'));
 id('progress').textContent='Step '+(stage+1)+' of '+pages.length;
 id('back').disabled=!stage;
 id('next').textContent=i===6?'Start again':'Next step';
 render();
 if(scroll){
   const el=window.innerWidth<806?id('quick'):id('steps');
   if(el.getBoundingClientRect().top<0 || window.innerWidth<806)el.scrollIntoView({block:'start'});
 }
}
function render(){
 stopTrees();
 const ok=id('inputs').checkValidity();
 id('invalid').hidden=ok;
 id('lesson').hidden=!ok;
 id('quick').hidden=!ok;
 id('work').querySelector('.pager').hidden=!ok;
 id('play').disabled=!ok;
 if(!ok){stop();id('answer').value='—';id('origin').textContent='Check your inputs';return}
 current=[labData.test[record][0],...getInputs()];
 x=encode(current);
 actual=x.every((v,i)=>v===test[record].x[i])?test[record].y:null;
 const estimate=mean(model.forest.map(t=>trace(t,x).estimate));
 id('answer').value=cash(estimate);
 id('mini').textContent='Age '+current[1]+' · BMI '+current[3]+' · '+cash(estimate);
 id('origin').textContent=actual===null?'Edited example · No known charge':'Test case '+(record+1)+' · Source row '+current[0];
 id('lesson').innerHTML=[dataView,encodingView,linearView,treeView,forestView,validationView,errorsView][stage]();
 [null,null,linearControls,treeControls,forestControls,validationControls,errorControls][stage]?.();
}
function navigate(hash){
 const pos=pages.findIndex(r=>r[0]===hash.slice(1));go(Math.max(0,pos),false,false);
}
function vector(a){
 return '<div class="vector">'+a.map((v,i)=>'<div class="'+(v?'lit':'')+'"><span>'+fields[i]+'</span><b>'+v+'</b></div>').join('')+'</div>'
}
const formatRow=r=>[r[0],r[1],cap(r[2]),r[3],r[4],cap(r[5]),cap(r[6]),r[7]==null?'Hidden':cash(r[7])];
const headings=['Row','Age','Sex','BMI','Children','Smoker','Region','Charge'];
function dataView(){
 const no=train.filter(r=>!r.x[4]),yes=train.filter(r=>r.x[4]);
 const split=labData.duplicate;
 return head('Prepare the data','Where do the 1,338 examples go?','Each row describes a person. The six features are the clues. The target is the medical charge in dollars. We hide that answer when making a prediction.')
 +'<div class="flow"><div><b>1,338</b>Raw rows</div><i>−</i><div><b>1</b>Repeat</div><i>=</i><div><b>1,337</b>Kept rows</div></div>'
 +'<p class="small">All seven columns are complete. Rows '+split.join(' and ')+' match exactly. We keep the first so an identical record cannot appear on both sides.</p>'
 +'<h3>Training and test split</h3><div class="split"><span style="flex:1069">80% training</span><span style="flex:268">20% test</span></div>'
 +duo(stat('Learn and compare','1,069 rows','Fit the weights and splits. Compare models with five validation folds.'),stat('Final check','268 rows','Keep these answers aside until the model has been chosen.'))
 +'<p class="small" style="margin-top:10px">Test size = round up (1,337 × 0.20) = 268. Training size = 1,337 − 268 = 1,069. Seed 42 repeats the shuffle.</p>'
 +'<h3>Two paths through the project</h3><div class="streams"><div><b>Training</b><span>1,069 examples + charges</span><i>→</i><span>Fit rules</span><i>→</i><span>Save models</span></div><div><b>Prediction</b><span>Your 6 inputs</span><i>→</i><span>8 encoded values</span><i>→</i><span>'+cash(mean(model.forest.map(t=>trace(t,x).estimate)))+'</span></div></div>'
 +'<p class="small">Training learns from known answers. Inference means using the learned rules on new inputs. The last step compares the estimate with a charge the model never saw.</p>'
 +'<h3>Follow your example</h3>'+table(headings,[formatRow(current)],0)
 +'<p>'+(actual===null?'This is an edited example based on the source row. We cannot score it against the old charge.':'This example came from the test set. The algorithms never see its charge during training. We will compare predictions with that charge in step 7.')+'</p>'
 +more('Look inside the training set',table(headings,labData.train.map(formatRow),-1,true))
 +'<h3>What patterns can a model learn?</h3>'
 +'<p>The mean charge is the sum of charges divided by the row count. Here is one training comparison by smoking status.</p>'
 +table(['Smoker','Rows','Charge sum','Mean'],[no,yes].map((g,i)=>[i?'Yes':'No',g.length,cash(summary(g).total),cash(summary(g).avg)]))
 +note('<b>Explain it in class.</b> We learn from labeled examples, so this is supervised learning. We predict a number, so this is regression. A group difference alone cannot establish cause.');
}
function encodingView(){
 const demo=[['Age',current[1],'Keep years',x[0]],['Body mass index',current[3],'Keep kg/m²',x[1]],['Children',current[4],'Keep count',x[2]],['Sex',cap(current[2]),'Male = 1',x[3]],['Smoker',cap(current[5]),'Yes = 1',x[4]],['Region',cap(current[6]),'NW, SE, SW','['+x.slice(5).join(', ')+']']];
 return head('Preprocessing','Six inputs become eight numbers','One-hot encoding turns each category into a switch. A value of 1 means the category applies. A value of 0 means it does not.')
 +table(['Feature','Raw value','Rule','Output'],demo)
 +'<h3>Your input vector x</h3>'+vector(x)
 +eq('3 numeric values + 1 sex flag + 1 smoking flag + 3 region flags = <b>8 inputs</b>')
 +'<p>The reference categories are female, no and Northeast. Northeast needs no switch of its own. This avoids a redundant column when the linear model includes an intercept.</p>'
 +table(['Region','Northwest','Southeast','Southwest'],['Northeast','Northwest','Southeast','Southwest'].map((r,i)=>[r,...[1,2,3].map(j=>+(j===i))]),['northeast','northwest','southeast','southwest'].indexOf(current[6]))
 +more('What are X and y? Why no scaling?', '<p><b>X</b> stacks the encoded feature vectors. For training it has 1,069 rows and 8 columns. <b>y</b> contains 1,069 known dollar charges. A pipeline learns the encoding separately inside each training fold to avoid leaking validation information.</p><p>BMI = weight in kilograms ÷ height in metres squared. This file already supplies BMI. The trees use thresholds and ordinary least squares works with these original units, so we keep the scales.</p>')
 +note('<b>Try it.</b> Change the region to Southwest and watch the last three values. The charge stays outside the vector.');
}
function linearView(){
 const names=['Intercept',...fields], row=[1,...x], pieces=row.map((v,i)=>v*fit.b[i]);
 return head('Model 1 · Ordinary least squares','How does the model learn a weight?','Linear regression starts with an intercept and adds each input multiplied by its weight. It learns one set of weights for all 1,069 training examples.')
 +eq('<div class="math">ŷ = b₀ + b₁x₁ + ··· + b₈x₈</div>ŷ is the estimated charge. Each b is a learned coefficient. Each x is an input.')
 +'<h3>Try changing the age coefficient</h3><p>Hold all other weights fixed. Move the slider and watch the training loss increase as you move away from the fitted weight.</p>'
 +range('adjust','Change in dollars per year',-250,250,0,5)
 +'<div id="loss"></div><button id="bestWeight">Restore fitted weight</button>'
 +more('Show the least-squares calculation, one elimination step at a time',
 '<p>Add a column of ones for the intercept to get matrix A with 1,069 rows and 9 columns. Minimize the sum of squared residuals, SSE = Σ(yᵢ − ŷᵢ)². Differentiating with respect to each weight and setting those derivatives to zero gives nine equations.</p>'
 +eq('<div class="math">(AᵀA)b = Aᵀy</div>Each cell on the left is a sum of products across training rows. The last column is the sum of an input times the charge. Aᵀ swaps rows and columns.')
 +'<p>For example, the age × age cell is the sum of squared ages, '+count(fit.history[0][1][1])+'. The age × charge cell is '+fmt(fit.history[0][1][9])+'.</p>'
 +range('elim','Columns solved',0,9,0)
 +'<div id="matrix"></div><p class="small">The browser uses elimination with pivoting. Each step divides the pivot row by its pivot, then subtracts multiples of that row to clear the other entries in that column. At step 9, the last column holds the weights. Python’s least-squares solver gives the same coefficients here.</p>')
 +'<h3>The fitted model applied to your inputs</h3>'+table(['Term','Input','Weight','Contribution'],names.map((name,i)=>[name,row[i],fmt(fit.b[i],5),cash(pieces[i])]))
 +eq(pieces.filter(v=>v!==0).map((v,i)=>(i&&v>0?'+ ':'')+cash(v)).join(' ')+' ≈ <strong>'+cash(linear(x))+'</strong>')
 +'<p>Amounts are rounded only for display. The intercept is a mathematical starting point. An age and BMI of zero would be outside this dataset.</p>'
 +more('Why compare with a median baseline?', '<p>The simplest model uses no inputs. Sort the training charges and pick the middle one. Its position is (1,069 + 1) ÷ 2 = 535. This constant minimizes absolute error among fixed guesses.</p>'+table(['Position','Sorted charge'],sortedCharges.slice(532,537).map((v,i)=>[533+i,cash(v)]),2))
 +note('<b>Limitation.</b> The age coefficient is the same for every row. A tree can learn different age rules for different groups.');
}
function linearControls(){
 function update(){
   const b=fit.b.slice(),shift=+id('adjust').value;
   b[1]+=shift;
   id('adjustVal').textContent=(shift>0?'+':'')+shift;
   const mse=mean(train.map(r=>(r.y-linear(r.x,b))**2));
   const minLoss=mean(train.map(r=>(r.y-linear(r.x))**2));
   const top=mean(train.map(r=>(r.y-linear(r.x,[b[0],fit.b[1]+250,...b.slice(2)]))**2));
   id('loss').innerHTML=duo(stat('Trial age weight',cash(b[1])+' / year','Trial prediction '+cash(linear(x,b))),stat('Training MSE',count(mse)+' USD²','Minimum '+count(minLoss)+' USD²'))
    +'<div class="meter"><div style="width:'+100*mse/top+'%"></div></div><p class="small">Mean squared error = sum of squared misses ÷ 1,069. This experiment changes one weight only. The fitted models below stay fixed.</p>';
 }
 function matrix(){
  const k=+id('elim').value;
  id('elimVal').textContent=k+' / 9';
  id('matrix').innerHTML=table(['Row','1','Age','BMI','Kids','Male','Smoker','NW','SE','SW',k===9?'Weights':'Right side'],fit.history[k].map((r,i)=>[i+1,...r.map(v=>fmt(Math.abs(v)<1e-8?0:v,k===9?5:2))]),k-1);
 }
 id('adjust').oninput=update;id('bestWeight').onclick=()=>{id('adjust').value=0;update()};
 id('elim').oninput=matrix;matrix();update();
}
function pathBlock(data,forest=false){
 return '<ol class="paths">'+data.nodes.map((s,i)=>{
  const dest=s.goesLeft?s.left:s.right;
  return '<li><strong>'+fields[s.j]+(s.j>=3?(x[s.j]?' (yes)':' (no)'):'')+' = '+x[s.j]+' '+(s.goesLeft?'≤':'&gt;')+' '+trim(s.cut,6)+'</strong><span>'+count(s.parent.n)+' '+(forest?'draws':'rows')+' · go '+(s.goesLeft?'left':'right')+' · keep '+count(dest.n)+'</span><small>Average charge changes from '+cash(s.parent.avg)+' to '+cash(dest.avg)+'</small></li>';
 }).join('')+'<li><strong>Leaf estimate '+cash(data.leaf.avg)+'</strong>'+cash(data.leaf.total)+' ÷ '+count(data.leaf.n)+' '+(forest?'draws':'rows')+' ≈ '+cash(data.leaf.avg)+'</li></ol>';
}
function leafRows(data){
 const m=new Map();
 for(const r of data.records){
   const ref=m.get(r.row)??{r,n:0};
   ref.n++;m.set(r.row,ref);
 }
 return more('Inspect the '+m.size+' distinct training rows in this leaf',table(['Source row','Age','BMI','Smoker','Charge','Copies','Contribution'],[...m.values()].map(({r,n})=>[r.row,r.x[0],r.x[1],r.x[4]?'Yes':'No',cash(r.y),n,cash(n*r.y)]),-1,true));
}
function treeView(){
 const tree=pathData(exampleTree,x,train);
 return head('Model 2 · Regression tree','How does a tree choose its questions?','A tree tests possible cuts. It prefers the cut that reduces the sum of squared errors (SSE) most. For each group, the prediction is its average training charge.')
 +'<div class="flex"><label>Maximum depth<select id="depth">'+[1,2,3,4,5,6].map(v=>'<option '+(v===depth?'selected':'')+'>'+v+'</option>').join('')+'</select></label><label>Minimum rows per leaf<select id="minLeaf">'+[5,10,20,40].map(v=>'<option '+(v===leafMin?'selected':'')+'>'+v+'</option>').join('')+'</select></label><button class="primary" id="grow">Train tree</button><button id="treeReset">Reset</button></div>'
 +'<p class="small" id="trained" aria-live="polite">'+(exampleTree===model.tree?'Original Python tree. ':'Browser-trained tree. ')+exampleTree.filter(t=>t.length===2).length+' leaves · Depth limit '+depth+' · Minimum '+leafMin+' rows. Training here uses the 1,069 training examples only. The saved test results stay fixed.</p>'
 +duo(stat('Single tree estimate',cash(tree.leaf.avg),'Your input follows '+tree.nodes.length+' questions.'),stat('Training MAE',cash(mean(train.map(r=>Math.abs(r.y-trace(exampleTree,r.x).estimate)))),'Error on the rows used to grow this tree.'))
 +'<h3>Your decision path</h3>'+pathBlock(tree)+leafRows(tree)
 +'<h3>Inspect how a split was learned</h3><label>Choose a question on this path<select id="splitPick">'+options(tree.nodes.map((s,i)=>(i+1)+'. '+fields[s.j]+' ≤ '+trim(s.cut)),Math.min(splitStep,tree.nodes.length-1))+'</select></label><div id="splitDetail"></div>'
 +note('<b>Why stop?</b> More questions create smaller groups. A very deep tree can memorize training noise and perform poorly on unfamiliar rows. This is overfitting.');
}
function treeControls(){
 const path=pathData(exampleTree,x,train);
 function detail(){
  splitStep=+id('splitPick').value;
  const s=path.nodes[splitStep],candidates=searchSplits(s.before,leafMin);
  const choices=[s,...candidates.filter(c=>c.j!==s.j||Math.abs(c.cut-s.cut)>1e-6)];
  id('splitDetail').innerHTML='<p class="small" style="margin:9px 0">The trainer checked '+candidates.length+' possible cuts at this node. Ranked by the drop in SSE, the selected cut is first. Try a different one to compare.</p>'
   +'<label>Candidate split<select id="candidate">'+options(choices.map((c,i)=>(i+1)+' · '+fields[c.j]+' ≤ '+trim(c.cut,6)+(i===0?' (chosen)':'')))+'</select></label><div id="gain"></div>';
  function compare(){
   const c=choices[+id('candidate').value],a=s.parent,[l,r]=divide(s.before,c.j,c.cut).map(summary);
   const drop=a.sse-l.sse-r.sse;
   id('gain').innerHTML=table(['Group','Rows','Mean charge','SSE (USD²)'],[['Parent',a],['Left (≤)',l],['Right (>)',r]].map(([label,g])=>[label,g.n,cash(g.avg),count(g.sse)]))
    +eq('Gain = parent SSE − left SSE − right SSE<br>'+count(a.sse)+' − '+count(l.sse)+' − '+count(r.sse)+' ≈ <b>'+count(drop)+' USD²</b> ('+fmt(100*drop/a.sse,2)+'% decrease)')
    +duo(stat('Left branch · '+l.n+' rows',cash(l.avg),fields[c.j]+' ≤ '+trim(c.cut,6)),stat('Right branch · '+r.n+' rows',cash(r.avg),fields[c.j]+' > '+trim(c.cut,6)))
    +'<p class="small">SSE = Σ(charge − group mean)². Each possible split is midway between two distinct input values. Both sides must contain at least '+leafMin+' rows. Comparing a candidate here does not replace the trained rule.</p>';
  }
  id('candidate').onchange=compare;compare();
 }
 id('splitPick').onchange=detail;detail();
 id('grow').onclick=()=>{
  depth=+id('depth').value;leafMin=+id('minLeaf').value;exampleTree=grow(depth,leafMin);splitStep=0;render();id('trained').textContent='Tree fitted on this device. '+id('trained').textContent;
 };
 id('treeReset').onclick=()=>{depth=3;leafMin=10;exampleTree=model.tree;splitStep=0;render()};
}
function forestView(){
 return head('Model 3 · Random forest','Watch 100 trees make one prediction','A random forest averages many different trees. Each tree learns from a new sample drawn with replacement, so some training rows repeat and some are left out.')
 +'<div class="flex"><button id="growCount" class="primary">Add trees one by one</button><button id="allCount">Use all 100</button></div>'
 +range('count','Trees included in the running mean',1,100,forestN)
 +'<figure><svg id="bars" class="chart" viewBox="0 0 600 145" preserveAspectRatio="none" role="img" aria-label="Estimates in training order with a line for the running mean"></svg><figcaption><span>Bars · Individual trees in training order</span><span style="color:var(--hot)">Line · Running mean</span></figcaption></figure>'
 +'<div id="partial" aria-live="off"></div><p class="small">The profile estimate uses all 100 trees. This experiment shows how the first few estimates combine. The curve need not move closer to the actual charge at every step.</p>'
 +'<h3>Look inside a single tree</h3>'
 +'<div class="flex"><label>Tree to inspect<select id="inspectTree">'+options(model.forest.map((t,i)=>'Tree '+(i+1)+' · '+cash(trace(t,x).estimate)),treeIndex)+'</select></label></div>'
 +'<div id="treeDetail"></div>'
 +note('<b>What makes the trees different?</b> Each tree draws 1,069 rows with replacement, considers up to seven of the eight encoded features at a split, and can ask up to six questions on a path. A leaf needs at least five distinct training rows. The forest is separate from the single tree in step 4.');
}
function forestControls(){
 const estimates=model.forest.map(t=>trace(t,x).estimate);
 let total=0;const running=estimates.map((v,i)=>(total+=v)/(i+1));
 const h=v=>138*v/Math.max(...estimates);
 function draw(){
  const n=forestN=+id('count').value;
  id('countVal').textContent=n+' / 100';
  const base=estimates.slice(0,n);
  id('bars').innerHTML=estimates.map((v,i)=>'<rect x="'+i*6+'" y="'+(145-h(v))+'" width="4.5" height="'+h(v)+'" fill="'+(i===treeIndex?'#112f43':i<n?'#249589':'#d9e5e3')+'"><title>Tree '+(i+1)+' · '+cash(v)+'</title></rect>').join('')+'<polyline fill="none" stroke="#ad4319" stroke-width="2.5" points="'+running.slice(0,n).map((v,i)=>(i*6+2)+','+(145-h(v))).join(' ')+'"/><circle cx="'+(n*6-4)+'" cy="'+(145-h(running[n-1]))+'" fill="#ad4319" r="4"/>';
  id('partial').innerHTML=eq('Running mean = sum of the first '+n+' estimates ÷ '+n+'<span class="big">'+cash(sum(base))+' ÷ '+n+' ≈ '+cash(running[n-1])+'</span>');
 }
 function detail(){
   treeIndex=+id('inspectTree').value;
   const rows=rowsForTree(treeIndex),unique=new Set(rows).size,t=model.forest[treeIndex],data=pathData(t,x,rows);
   id('treeDetail').innerHTML=duo(stat('Distinct examples',count(unique),'Out of '+count(rows.length)+' draws'),stat('Repeated draws',count(rows.length-unique),'Some examples count more than once.'))
   +more('See the first 12 bootstrap draws',table(['Draw','Source row','Age','BMI','Charge'],rows.slice(0,12).map((r,i)=>[i+1,r.row,r.x[0],r.x[1],cash(r.y)])))
   +'<h3>Path through tree '+(treeIndex+1)+'</h3>'+pathBlock(data,true)+leafRows(data)
   +more('See all 100 estimates and running means',table(['Tree','Estimate','Running total','Mean so far'],estimates.map((v,i)=>[i+1,cash(v),cash(running[i]*(i+1)),cash(running[i])]),treeIndex,true));
   draw();
 }
 id('count').oninput=()=>{stopTrees();draw()};
 id('inspectTree').onchange=detail;
 id('allCount').onclick=()=>{stopTrees();id('count').value=100;draw()};
 id('growCount').onclick=()=>{
   stop();if(tick!==null){stopTrees();return}
   if(forestN===100){id('count').value=1;draw()}
   id('growCount').textContent='Pause adding trees';
   tick=setInterval(()=>{id('count').value=forestN+1;draw();if(forestN>=100)stopTrees()},120);
 };
 detail();
}
function validationView(){
 return head('Model selection','Which model wins on unseen practice rows?','Five-fold cross-validation uses the 1,069 training rows only. Each round fits fresh models on four groups and checks their answers on the remaining group. Each row gets one turn in validation.')
 +'<h3>Select a validation fold</h3><div class="foldbar">'+cv.map((_,i)=>'<button type="button" data-fold="'+i+'" aria-pressed="'+(i===fold)+'">Fold '+(i+1)+'</button>').join('')+'</div>'
 +'<div id="foldDetail"></div><h3>Compare all five rounds</h3>'
 +table(['Model','Fold 1','Fold 2','Fold 3','Fold 4','Fold 5','Mean MAE'],methodNames.map((n,i)=>[n,...cv.map(f=>cash(f[i].mae,0)),cash(cvMAE[i])]),selected)
 +eq('Forest mean MAE = ('+cv.map(f=>cash(f[3].mae)).join(' + ')+') ÷ 5 ≈ <b>'+cash(cvMAE[3])+'</b>')
 +'<p>MAE means mean absolute error, the average size of a miss. Each fold has equal weight in the final comparison. We use the full precision of the underlying scores.</p>'
 +note('<b>'+methodNames[selected]+' wins.</b> Its average validation error was lowest. Python then refitted the models on all 1,069 training rows before checking the untouched 268 test records. Editing a single example changes predictions, while this original model comparison stays fixed.');
}
function validationControls(){
 function update(){
  const [indices,cols]=labData.folds[fold],n=indices.length,part=cv[fold];
  id('foldDetail').innerHTML='<div class="split"><span style="flex:'+(train.length-n)+'">'+(train.length-n)+' train</span><span style="flex:'+n+'">'+n+' check</span></div>'
  +table(['Model','Sum of absolute errors','÷ rows','Fold MAE'],part.map((m,i)=>[methodNames[i],cash(sum(m.ae)),n,cash(m.mae)]))
  +more('Audit all '+n+' held-out rows in fold '+(fold+1),'<p>Each estimate below comes from the Python model fitted without this group. The browser compares it with the known charge.</p>'+table(['Source row','Actual','Median','Linear','Tree','Forest','Forest |error|'],indices.map((idx,j)=>[train[idx].row,cash(train[idx].y),...cols.map(col=>cash(col[j])),cash(part[3].ae[j])]),-1,true));
  document.querySelectorAll('[data-fold]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.fold===fold)));
 }
 document.querySelectorAll('[data-fold]').forEach(b=>b.onclick=()=>{fold=+b.dataset.fold;update()});update();
}
function errorsView(){
 return head('Final evaluation','How far off was the prediction?','Here the model sees only your six inputs. For an original test case we can now reveal the charge, subtract the estimate and measure the miss.')
 +'<label>Model to evaluate<select id="metricModel">'+options(methodNames,metricModel)+'</select></label><div id="scoreDetail"></div>'
 +'<h3>Compare all 268 test records</h3>'
 +table(['Model','MAE','RMSE','R²'],testScores.map((v,i)=>[methodNames[i],cash(v.mae),cash(v.rmse),fmt(v.r2,3)]),selected)
 +note('<b>What should I say in class?</b> The forest reduced mean absolute error by '+fmt(100*(1-testScores[3].mae/testScores[0].mae),1)+'% compared with the median guess. But '+testScores[3].ae.filter(v=>v>10000).length+' predictions missed by more than $10,000. The average cannot guarantee any one estimate.')
 +'<h3>Explore individual misses</h3><div class="flex"><button id="worst">Show largest error</button><button id="first">First test case</button></div><div id="testTable"></div>';
}
function errorControls(){
 function update(){
   const j=metricModel=+id('metricModel').value, s=testScores[j],v=predict([{x}])[0][j],n=test.length;
   const miss=actual===null?null:actual-v;
   id('scoreDetail').innerHTML='<h3>Your current example</h3>'+duo(stat('Predicted charge',cash(v),methodNames[j]),stat('Recorded charge',actual===null?'Unknown':cash(actual),actual===null?'Edited example':'Test case '+(record+1)))
   +(actual===null?note('The edited example has no known answer. <button id="useOriginal">Restore test case '+(record+1)+'</button> to measure a real error.'):
    eq('Residual = actual − predicted<br>'+cash(actual)+' − ('+cash(v)+') ≈ <b>'+cash(miss)+'</b><br>Absolute error = <b>'+cash(Math.abs(miss))+'</b><br>Squared error = <b>'+fmt(miss**2)+' USD²</b>')
    +'<p>'+(miss<0?'A negative residual means this prediction was too high.':miss>0?'A positive residual means this prediction was too low.':'This prediction matched exactly.')+' Taking the absolute value stops positive and negative errors canceling each other.</p>')
   +'<h3>Aggregate over the original test set</h3><p>These calculations use all 268 original test cases, even if the current example is edited. The browser uses unrounded values.</p>'
   +eq('<b>MAE</b> = sum of absolute errors ÷ n<br>'+cash(sum(s.ae))+' ÷ '+n+' ≈ <b>'+cash(s.mae)+'</b>')
   +eq('<b>MSE</b> = sum of squared errors ÷ n<br>'+fmt(s.sse)+' ÷ '+n+' ≈ '+fmt(s.mse)+' USD²<br><b>RMSE</b> = √MSE ≈ <b>'+cash(s.rmse)+'</b>')
   +'<p>Root mean squared error gives bigger misses extra weight, then takes the square root to return to dollars.</p>'
   +eq('<b>R²</b> = 1 − SSE ÷ SST<br>1 − '+fmt(s.sse)+' ÷ '+fmt(s.sst)+' ≈ <b>'+fmt(s.r2,4)+'</b>')
   +'<p>SSE adds up squared prediction errors. SST adds up squared distances from the mean test charge of '+cash(s.avg)+'. '+(s.r2<0?'A negative R² means this model had more squared error than using the test mean.':'This model explains about '+fmt(100*s.r2,1)+'% of the variation in test charges.')+' R² is different from the percentage of correct answers.</p>';
   if(id('useOriginal'))id('useOriginal').onclick=()=>loadCase(record);
   id('testTable').innerHTML=table(['Case','Actual','Prediction','Residual','|Error|','Error²'],test.map((r,i)=>['<button data-case="'+i+'">'+(i+1)+'</button>',cash(r.y),cash(predictions[i][j]),cash(s.errors[i]),cash(s.ae[i]),fmt(s.se[i])]),actual===null?-1:record,true);
 }
 function choose(i){loadCase(i);id('lesson').scrollIntoView({block:'start'})}
 id('metricModel').onchange=update;
 id('worst').onclick=()=>{const a=testScores[metricModel].ae;choose(a.indexOf(Math.max(...a)))};
 id('first').onclick=()=>choose(0);
 id('testTable').onclick=e=>{if(e.target.hasAttribute('data-case'))choose(+e.target.dataset.case)};
 update();
}
id('record').innerHTML=options(test.map((r,i)=>'Case '+(i+1)+' · Row '+r.row));
id('steps').innerHTML=pages.map(([route,label],i)=>'<a href="#'+route+'"><i>'+(i+1)+'</i>'+label+'</a>').join('');
id('steps').querySelectorAll('a').forEach((a,i)=>a.onclick=e=>{e.preventDefault();stop();go(i)});
id('editor').open=!window.matchMedia('(max-width:805px)').matches;
id('inputs').oninput=()=>{stop();render()};
id('inputs').onsubmit=e=>e.preventDefault();
id('record').onchange=()=>{stop();loadCase(+id('record').value)};
id('restore').onclick=()=>{stop();loadCase(record)};
id('return').onclick=()=>{
 if(id('inputs').checkValidity())try{sessionStorage.setItem('insurance-return',JSON.stringify(getInputs().map(cap)))}catch{}
};
id('next').onclick=()=>{stop();go((stage+1)%pages.length)};
id('back').onclick=()=>{stop();go(Math.max(0,stage-1))};
id('work').addEventListener('pointerdown',stop);
id('work').addEventListener('keydown',stop);
id('pause').onclick=stop;
id('edit').onclick=()=>{stop();id('editor').open=true;id('inputs').closest('aside').scrollIntoView({block:'start'});id('age').focus({preventScroll:true})};
id('play').onclick=()=>{
 if(timer!==null){stop();return}
 stopTrees();
 if(stage===6)go(0,false);
 if(window.innerWidth<806)id('quick').scrollIntoView({block:'start'});
 id('play').textContent='Pause walkthrough';id('pause').hidden=false;
 timer=setInterval(()=>{
   if(stage===6){stop();return}
   go(stage+1,false);
   if(window.innerWidth<806)id('quick').scrollIntoView({block:'start'});
   if(stage===6)stop();
 },12000);
};
window.addEventListener('hashchange',()=>{stop();navigate(location.hash)});
setInputs(labData.test[0].slice(1,7));
try{
 const saved=JSON.parse(sessionStorage.getItem('insurance-profile')||'null');
 sessionStorage.removeItem('insurance-profile');
 if(Array.isArray(saved)&&saved.length===6){
   setInputs(saved.map(v=>String(v).toLowerCase()));
   if(!id('inputs').checkValidity()||!id('region').value||!id('sex').value||!id('smoker').value||!id('children').value)setInputs(labData.test[0].slice(1,7));
   else{
     const i=labData.test.findIndex(r=>r.slice(1,7).every((v,j)=>v===getInputs()[j]));
     if(i>=0){record=i;id('record').value=i}
   }
 }
}catch{}
navigate(location.hash);
