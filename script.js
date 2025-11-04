async function fetchProductData() {
    try {
        const response = await fetch('https://fakestoreapi.com/products');
        const products = await response.json();

        let container = document.getElementById("productContainer")

         products.map((product) => {
            return  container.innerHTML +=  ` <div class="product">
            <img src="${product.image}">
                <h3>${product.title}</h3>
                <p> ${product.description.substring(0, 50)}...</p>
                <p><strong>Prince: </strong> $${product.price}</p>
            </div>`;
        }).join("")
    } catch (error) {
        console.error("Error fetching products or resolving details:", error);
    }
}

fetchProductData()