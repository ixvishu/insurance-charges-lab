// Reproduce the training calculations and run the frozen Python predictors.
// A row is [source row number, age, sex, BMI, children, smoker, region, charge].
const fields = ['Age','BMI','Children','Male','Smoker','Northwest','Southeast','Southwest'];
const methodNames = ['Median baseline','Linear regression','Decision tree','Random forest'];
function encode(r) {
  return [r[1],r[3],r[4],+(r[2]==='male'),+(r[5]==='yes'),
    +(r[6]==='northwest'),+(r[6]==='southeast'),+(r[6]==='southwest')];
}
const sum = a=>a.reduce((s,v)=>s+v,0);
const mean = a=>sum(a)/a.length;
const dot = (x,y)=>sum(x.map((v,i)=>v*y[i]));
const points = rows=>rows.map(r=>({row:r[0],x:encode(r),y:r[7]}));
const train=points(labData.train), test=points(labData.test);
const sortedCharges=train.map(r=>r.y).sort((a,b)=>a-b);
const baseline=sortedCharges[Math.floor(sortedCharges.length/2)];
function summary(rows) {
  const values=rows.map(r=>r.y), total=sum(values), avg=total/rows.length;
  const sse=sum(values.map(y=>(y-avg)**2));
  return {n:rows.length,total,avg,sse,mse:sse/rows.length};
}
// Form the normal equations and solve with partial pivoting. Python uses
// least squares directly. The numerical solutions agree on this dataset.
function fitLinear(rows) {
  const features=rows.map(r=>[1,...r.x]);
  const cols=features[0].map((_,j)=>features.map(r=>r[j]));
  const y=rows.map(r=>r.y);
  const matrix=cols.map(x=>[...cols.map(z=>dot(x,z)),dot(x,y)]);
  const a=matrix.map(r=>r.slice()), n=a.length;
  const history=[matrix];
  for(let k=0;k<n;k++){
    let pivot=k;
    for(let i=k+1;i<n;i++) if(Math.abs(a[i][k])>Math.abs(a[pivot][k])) pivot=i;
    [a[k],a[pivot]]=[a[pivot],a[k]];
    const d=a[k][k];
    if(Math.abs(d)<1e-10)throw Error('This training matrix is singular.');
    for(let j=k;j<=n;j++)a[k][j]/=d;
    for(let i=0;i<n;i++)if(i!==k){
      const f=a[i][k];
      for(let j=k;j<=n;j++)a[i][j]-=f*a[k][j];
    }
    history.push(a.map(r=>r.slice()));
  }
  return {b:a.map(r=>r[n]),history};
}
const fit=fitLinear(train);
const linear=(x,b=fit.b)=>dot([1,...x],b);
function trace(t,x){
  const steps=[];
  let node=0;
  while(t[node].length===4){
    const [j,cut,left,right]=t[node], goesLeft=Math.fround(x[j])<=cut;
    steps.push({j,cut,goesLeft,node});
    node=goesLeft?left:right;
  }
  return {steps,node,estimate:t[node][0],n:t[node][1]};
}
function predict(rows){
  return rows.map(({x})=>[baseline,linear(x),trace(model.tree,x).estimate,
    mean(model.forest.map(t=>trace(t,x).estimate))]);
}
function divide(rows,j,cut){
  const left=[],right=[];
  for(const r of rows)(Math.fround(r.x[j])<=cut?left:right).push(r);
  return [left,right];
}
// Scan every distinct, permissible midpoint using running sums to score it.
function searchSplits(rows,minLeaf=10) {
  const parent=summary(rows), candidates=[];
  for(let j=0;j<8;j++){
    const sorted=rows.slice().sort((a,b)=>a.x[j]-b.x[j]);
    let total=0;
    for(let i=1;i<sorted.length;i++){
      total+=sorted[i-1].y;
      const a=Math.fround(sorted[i-1].x[j]), b=Math.fround(sorted[i].x[j]);
      if(i<minLeaf || sorted.length-i<minLeaf || b<=a+1e-7)continue;
      const gain=i*(total/i-parent.avg)**2+(parent.n-i)*((parent.total-total)/(parent.n-i)-parent.avg)**2;
      candidates.push({j,cut:(a+b)/2,gain});
    }
  }
  return candidates.sort((a,b)=>b.gain-a.gain);
}
function trainTree(rows,depth,minLeaf=10,tree=[]){
  const id=tree.length,stats=summary(rows);
  tree.push([stats.avg,stats.n]);
  if(depth>0 && stats.n>=2*minLeaf && stats.sse>1e-8){
    const best=searchSplits(rows,minLeaf)[0];
    if(best){
      const {j,cut}=best,[l,r]=divide(rows,j,cut);
      tree[id]=[j,cut,trainTree(l,depth-1,minLeaf,tree),trainTree(r,depth-1,minLeaf,tree)];
    }
  }
  return id;
}
function grow(depth=3,minLeaf=10){
  const tree=[];
  trainTree(train,depth,minLeaf,tree);
  return tree;
}
function pathData(t,x,rows){
  const result=trace(t,x);
  let part=rows;
  const nodes=result.steps.map(step=>{
    const before=part,[l,r]=divide(part,step.j,step.cut);
    part=step.goesLeft?l:r;
    const parent=summary(before),left=summary(l),right=summary(r);
    return {...step,before,parent,left,right,gain:parent.sse-left.sse-right.sse};
  });
  return {...result,nodes,leaf:summary(part),records:part};
}
const predictions=predict(test);
function metrics(truth,preds){
  const avg=mean(truth),errors=truth.map((v,i)=>v-preds[i]);
  const ae=errors.map(Math.abs),se=errors.map(e=>e*e);
  const sse=sum(se),sst=sum(truth.map(v=>(v-avg)**2));
  return {avg,errors,ae,se,sse,sst,mae:mean(ae),mse:mean(se),rmse:Math.sqrt(mean(se)),r2:1-sse/sst};
}
const testScores=methodNames.map((_,i)=>metrics(test.map(r=>r.y),predictions.map(p=>p[i])));
const cv=labData.folds.map(([indices,forecasts])=>forecasts.map(col=>metrics(indices.map(i=>train[i].y),col)));
const cvMAE=methodNames.map((_,i)=>mean(cv.map(f=>f[i].mae)));
const selected=cvMAE.indexOf(Math.min(...cvMAE));
