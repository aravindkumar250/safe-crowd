const input = document.getElementById("fileInput");

input.addEventListener("change", function(){

const file = input.files[0];

if(file){

const reader = new FileReader();

reader.onload = function(e){

let img = document.createElement("img");
img.src = e.target.result;
img.width = 400;

document.body.appendChild(img);

}

reader.readAsDataURL(file);

}

});