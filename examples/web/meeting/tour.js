"use strict";

// Teaching notes are separate from the model, method and recorded agent outputs.
// The first eight URLs are shared bookmarks. Append new stops without renumbering them.
const route=[
 {group:"Kandinsky · Decisions and shortcuts",path:"pairs/balanced/ice5/purple",
  title:"What supports Yes?",
  point:"Start with three checks. Is the answer right? Do the concept contributions recover the model’s score? Do the words match what you see?",
  evidence:"Both triangles are blue. They add 1.592 to the Yes score and the diamond adds 0.332. Together they recover 1.924. A contribution from the diamond alone doesn’t tell us whether changing its color would flip the answer.",
  action:"Open Show evidence and compare the observer’s image with its description of the two triangles."},
 {path:"pairs/balanced/ice5/split-orange",compare:1,
  title:"Why does the answer change to No?",
  point:"A positive contribution can support Yes even when the final answer is No.",
  evidence:"The red and blue triangles lower the Yes score by 2.520. The orange diamond adds 0.332, leaving −2.188. The score is below zero and the triangles really do differ.",
  action:"Compare the diamond’s contribution with example 1. The color changes, but this model gives both colors the same weight."},
 {path:"pairs/biased/ice5/red-orange",compare:4,
  title:"Right answer, wrong reason?",
  point:"The answer is correct, but the model learned a shortcut. During training, an orange diamond always accompanied a matching pair.",
  evidence:"The orange diamond adds 1.732, twice the 0.866 from the matching red triangles. The task depends only on the colors of the triangles.",
  action:"Predict what will happen in example 4 when only the diamond changes color."},
 {path:"pairs/biased/ice5/red-purple",compare:3,
  title:"Can the diamond flip the decision?",
  point:"The model is wrong. The explanation faithfully shows how it got there.",
  evidence:"Both triangles are still red. Replacing orange with purple changes the diamond’s contribution from +1.732 to −1.409. The triangles still add 0.866, so the model’s Yes score falls below zero.",
  action:"Compare the two images. The correct answer stays Yes while the prediction flips to No."},
 {group:"Kandinsky · Recovery and language",path:"pairs/biased/ice3/red-purple",compare:4,
  title:"Can the explanation reverse the answer?",
  point:"Keep the image and classifier from example 4. Reduce the number of concepts fitted by ICE from five to three.",
  evidence:"The smaller dictionary misses the purple diamond. It recovers +0.866 from the red triangles, while the model scores −0.543. The explanation points to Yes even though the model says No.",
  action:"Compare the contributions with example 4. Lowering the display threshold cannot restore a concept the method never captured."},
 {path:"pairs/balanced/ice3/purple",compare:1,
  title:"Same decision, different score",
  point:"An explanation can agree with the decision and still miss part of the score.",
  evidence:"Return to the matching blue pair from example 1. ICE with three concepts recovers +1.592. The missing +0.332 from the purple diamond leaves a gap to the model’s +1.924, but both scores imply Yes.",
  action:"Compare this gap with example 5. Whether an omission changes the decision depends on how close the score is to zero."},
 {path:"pairs/balanced/ice5/mixed-orange",compare:2,
  title:"Do the words follow the shapes?",
  point:"Moving the shapes changes where the evidence appears. The numerical explanation stays the same.",
  evidence:"The mixed pair still contributes −2.520 and the diamond +0.332. Now the triangles are on the left and the diamond is at the bottom right.",
  action:"Compare the location phrases with example 2. A score check alone would miss a wrong location."},
 {path:"pairs/balanced/ice5grouped/purple",compare:1,
  title:"Does the concept name fit?",
  point:"The numbers still add up, but a concept name can mislead you.",
  evidence:"We grouped the two matching-pair concepts after fitting ICE. The name “Blue triangle, red triangle” covers both colors across examples. This image contains only blue triangles.",
  action:"In Show evidence, compare the naming examples with the observer’s reply. Which words describe the group, and which describe this image?"},
 {group:"Vehicle drawings · A missing concept",path:"vehicles/parts/ice/x3",compare:10,
  title:"What did ICE leave out?",
  point:"A recognizable concept can explain part of a prediction without explaining the whole score.",
  evidence:"The classifier gives Bicycle 5 points. ICE recovers 3 from the wheels. Its dictionary leaves out the basket, so the explanation falls 2 points short.",
  action:"Keep the drawing and classifier fixed. In example 10, change only the explanation method."},
 {path:"vehicles/parts/mcd/x3",compare:9,
  title:"Where did the missing points go?",
  point:"MCD keeps the part of the representation left over after extracting the main concepts.",
  evidence:"On this drawing the residual captures the basket. Its 2 points and the wheels’ 3 points recover all 5. A residual need not have such a clear meaning on other inputs.",
  action:"Compare the basket’s highlighted area with the wheels. Then set the relevance threshold to 0.90. The text gets shorter, but the reporter still counts both terms."},
 {group:"Handwritten digits · Reading errors",path:"digits/cnn/cbm/489-1773",compare:12,
  title:"Can you check the sum by eye?",
  point:"Here the model predicts two digits before adding them. You can check both intermediate decisions yourself.",
  evidence:"The convolutional model reads 3 on the left and 6 on the right. The explanation recovers the sum of 9, which agrees with the labels.",
  action:"Look at the left digit before switching to the linear model in example 12."},
 {path:"digits/linear/cbm/489-1773",compare:11,
  title:"Where did the extra two come from?",
  point:"The explanation can faithfully describe a mistake and help locate it.",
  evidence:"The linear model reads the left digit as 5 and the right as 6. Its sum of 11 is wrong, but the contributions recover it exactly. The observer says the left digit resembles a 3.",
  action:"Compare the observer’s reply with the model’s digit label. The disagreement occurs before the addition."},
 {group:"Sentence prefixes · Missing information",path:"words/toy/axbench/from",compare:14,
  title:"Why do Cup and Pot tie?",
  point:"Two plausible concepts miss the distinction that matters to this toy predictor.",
  evidence:"Pouring and Beverage give both words 3 points. The predictor uses “from” to favor Pot, scoring it 4 against Cup’s 2. There is no single correct next word in this task.",
  action:"Check whether either concept distinguishes pouring into something from pouring out of it."},
 {path:"words/toy/direction/from",compare:13,
  title:"What does Direction add?",
  point:"A single additional concept can account for the difference between two scores.",
  evidence:"Our extension adds Direction. For “from” it subtracts 1 from Cup and adds 1 to Pot. Both recovered scores now match the toy model.",
  action:"Compare with the two-concept version. The sentence and predictor stay fixed."},
 {group:"Photographs · Same zebra, different explanations",path:"imagenet/resnet50/ice/0",compare:16,
  title:"How close does ICE get?",
  point:"On a real photograph, a convincing stripe description and exact score recovery are different checks.",
  evidence:"ResNet-50 predicts zebra with a score of 21.894. ICE reconstructs 22.119. The terms explain that reconstructed score, leaving a gap of about 0.225.",
  action:"Inspect the reference photographs behind a stripe name. Then compare the same prediction with MCD."},
 {path:"imagenet/resnet50/mcd/0",compare:15,
  title:"Same zebra, a different decomposition",
  point:"The same classifier can support different concept explanations of the same prediction.",
  evidence:"MCD recovers the full zebra score of 21.894. That checks the arithmetic. It cannot tell us whether a name like “Banded legs” describes the highlighted pixels.",
  action:"In Show evidence, compare a concept’s reference photographs with the observer’s input for this zebra."},
 {path:"places365/ft/terms/0",compare:16,
  title:"What if the task is to name the scene?",
  point:"A feature can support different predictions when the task changes.",
  evidence:"The scene classifier predicts “watering hole” from the same zebra photo. Stripes contribute to that score. This image has no reference scene label here, so we cannot mark the prediction correct or incorrect.",
  action:"Look for evidence about the surroundings. How much of the wording describes the animal instead?"},
 {group:"Small images · Labels and evidence",path:"cifar10/lf_cbm/terms/2",
  title:"Why did an airplane become a ship?",
  point:"A model can give a wrong answer that its concept scores explain exactly.",
  evidence:"The dataset label is airplane. The classifier predicts ship, with positive contributions from “a boat” and “the ocean”. These labels describe model responses. The objects may be absent from the picture.",
  action:"Inspect the observer’s input. Can you independently recognize the objects suggested by the names?"},
 {path:"cifar100/sparse_ft/terms/9",
  title:"An apple explained by an orange wig?",
  point:"Even a correct prediction can come with an implausible feature name.",
  evidence:"The classifier predicts apple. “Orange wig” is a tentative name inferred from other images for a feature that raises the apple score. The observer describes a green apple.",
  action:"Compare the naming references and the current image. A pattern shared across images need not be the same object."},
 {group:"Bird species · Two classifiers",path:"cub/lf_cbm/terms/190",compare:21,
  title:"Which woodpecker?",
  point:"A concept supplied by a trained model can still be difficult to interpret.",
  evidence:"The label is Red-headed Woodpecker, but this classifier predicts Red-bellied Woodpecker. The concept “red legs” adds to that prediction while the observer describes the head.",
  action:"Check the highlighted area yourself. The model’s name and the observer’s wording are separate claims."},
 {path:"cub/sparse_ft/terms/190",compare:20,
  title:"A better prediction, better names?",
  point:"The second classifier gets the species right. Its feature names are still open to question.",
  evidence:"The sparse classifier predicts Red-headed Woodpecker. Names such as “Dog’s fur” came from reference images, while the observer describes the bird’s head.",
  action:"Compare this with example 20. Both the classifier and the source of the names changed, so this pair cannot isolate the effect of naming."},
 {group:"GPT-2 · Where to explain a prediction",path:"language/gpt2/7/5",compare:23,
  title:"Which earlier words matter?",
  point:"GPT-2 predicts “robot”, the next word in the passage. The explanation targets that token’s score.",
  evidence:"A sparse autoencoder reconstructs the state before block 8. One highlighted token is an earlier occurrence of “robot”. The reconstructed score is about −108.606, compared with −94.086 in GPT-2.",
  action:"Read the marked passage in Show evidence. Then switch to the output layer without changing the text or GPT-2."},
 {path:"language/gpt2/12/5",compare:22,
  title:"Same next token, different layer",
  point:"Changing the layer changes what the explanation can capture, even though the predictor stays fixed.",
  evidence:"At the output layer the recovered score is about −99.924, closer to GPT-2’s −94.086 on this passage. The strongest highlighted token is now the final “a”. One example cannot establish which layer is generally better.",
  action:"Compare the marked tokens at both layers. Judge the prediction, the recovered score and the words separately."}
];

function setupTour(){
 let group;
 for(const [index,entry] of route.entries()){
   if(entry.group){
     group=node("optgroup");
     group.label=entry.group;
     $("tour-stop").append(group);
   }
   group.append(new Option((index+1)+" / "+route.length+" · "+entry.title,index+1));
 }
 $("tour-stop").onchange=()=>{location.hash="tour/"+$("tour-stop").value;};
 $("tour-info").onclick=()=>{
   const index=stops.indexOf(current.path);
   const {title,point,evidence,action,compare}=route[index];
   const body=open(title);
   body.className="tour-notes";
   body.append(node("p",point,"takeaway"),node("h3","What to notice"),node("p",evidence),
     node("h3","Try it"),node("p",action));
   if(realization==="original"||$("threshold").valueAsNumber!==0.1){
     body.append(node("p","These notes refer to Extended at relevance > 0.10. Your current settings may show different details.","supplement"));
   }
   const links=node("div","","actions");
   if(compare){
     const other=node("a","Compare with example "+compare+" →");
     other.href="#tour/"+compare;
     links.append(other);
   }
   const inspect=node("button","Show evidence");
   inspect.disabled=$("inspect").disabled;
   inspect.onclick=()=>{$("detail").close();$("inspect").click();};
   links.append(inspect);
   body.append(links);
 };
}

function navigation({d,input,set,path}){
 const pos=touring?stops.indexOf(path):d.inputs.indexOf(input);
 const size=touring?stops.length:d.inputs.length;
 $("tour-info").hidden=$("tour-stop").hidden=!touring;
 $("counter").hidden=touring;
 $("context").textContent=touring?"About the setup":"About this example";
 $("tour").textContent=touring?"Leave tour":"Guided tour";
 if(touring)$("tour-stop").value=String(pos+1);
 else $("counter").textContent=(pos+1)+" / "+size;
 $("before").disabled=pos<=0;
 $("after").disabled=!touring&&pos===size-1;
 $("after").textContent=touring?(pos===size-1?"End tour":"Next example →"):
   (set==="words"?"Next sentence →":set==="language"?"Next prefix →":"Next image →");
}
