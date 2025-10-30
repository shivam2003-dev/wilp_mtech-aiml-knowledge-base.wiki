
<h2>⚙️ 2️⃣ What <code inline="">.fit()</code> does</h2>
<p><strong><code inline="">pca.fit()</code></strong> = <em>“Learn” from the data.</em></p>
<p>When you call:</p>
<pre><code class="language-python">pca.fit(scaled_data)
</code></pre>
<p>PCA:</p>
<ul>
<li>
<p>Computes the <strong>mean</strong> of each feature</p>
</li>
<li>
<p>Calculates the <strong>covariance matrix</strong></p>
</li>
<li>
<p>Finds the <strong>eigenvectors</strong> and <strong>eigenvalues</strong></p>
</li>
<li>
<p>Selects the <strong>top 2 components</strong> (since <code inline="">n_components=2</code>) that explain most variance</p>
</li>
</ul>
<p>👉 In short:<br>
<code inline="">fit()</code> finds the <em>directions</em> of maximum variance — i.e., <strong>the new coordinate system (axes)</strong>.</p>
<p>Think of this as <strong>training</strong> PCA on your data.</p>
<hr>
<h2>⚙️ 3️⃣ What <code inline="">.transform()</code> does</h2>
<p><strong><code inline="">pca.transform()</code></strong> = <em>“Apply” what was learned.</em></p>
<p>When you call:</p>
<pre><code class="language-python">scaled_pca = pca.transform(scaled_data)
</code></pre>
<p>PCA:</p>
<ul>
<li>
<p>Projects each data point onto the new <strong>principal components</strong> found during <code inline="">fit()</code></p>
</li>
<li>
<p>Gives you new coordinates (in the new 2D PCA space)</p>
</li>
</ul>
<p>👉 In short:<br>
<code inline="">transform()</code> converts your original features into <strong>PCA components</strong> (new columns like PC1, PC2).</p>
<hr>
