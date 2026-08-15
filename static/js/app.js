document.addEventListener('DOMContentLoaded', () => {
    // 1. Theme Switcher
    const themeDropdown = document.getElementById('themeDropdown');
    themeDropdown.addEventListener('change', (e) => {
        document.body.setAttribute('data-theme', e.target.value);
    });

    // 2. Tab Navigation
    const tabs = document.querySelectorAll('.tab');
    const tabContents = document.querySelectorAll('.tab-content');
    
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            tab.classList.add('active');
            document.getElementById(tab.dataset.target).classList.add('active');
        });
    });

    // List of all 19 form fields
    const allFields = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
        'tenure', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
        'MonthlyCharges', 'TotalCharges', 'PhoneService', 
        'MultipleLines', 'InternetService', 'OnlineSecurity', 
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 
        'StreamingTV', 'StreamingMovies'
    ];

    // 3. Load Random Customer
    const btnLoadRandom = document.getElementById('btnLoadRandom');
    btnLoadRandom.addEventListener('click', async () => {
        btnLoadRandom.textContent = 'Loading...';
        try {
            const response = await fetch('/get_random_customer');
            if (response.ok) {
                const data = await response.json();
                
                // Fill all available form fields
                allFields.forEach(field => {
                    const el = document.getElementById(field);
                    if (el && data[field] !== undefined) {
                        el.value = data[field];
                    }
                });
                
            } else {
                alert('Failed to load random customer. Please ensure the synthetic dataset exists.');
            }
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while fetching the data.');
        }
        btnLoadRandom.textContent = '🎲 Load Random Customer (Click Me!)';
    });

    // 4. Single Prediction Form Submit
    const predictForm = document.getElementById('predictForm');
    predictForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btnPredict = document.getElementById('btnPredict');
        btnPredict.textContent = 'Analyzing...';
        btnPredict.disabled = true;

        let requestData = {};
        
        // Grab all values from the form
        allFields.forEach(field => {
            const el = document.getElementById(field);
            if (el) {
                requestData[field] = el.value;
            }
        });

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(requestData)
            });
            
            const result = await response.json();
            
            if (response.ok) {
                updatePredictionUI(result.churn_probability, result.churn_prediction);
            } else {
                alert('Error: ' + result.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the server.');
        }
        
        btnPredict.textContent = 'Analyze Churn Risk';
        btnPredict.disabled = false;
    });

    function updatePredictionUI(probability, prediction) {
        const probDisplay = document.getElementById('probDisplay');
        const predLabel = document.getElementById('predLabel');
        const predMessage = document.getElementById('predMessage');
        
        const probPercentage = (probability * 100).toFixed(1);
        
        probDisplay.textContent = `${probPercentage}%`;
        
        if (prediction === 'Yes') {
            probDisplay.className = 'probability prob-high';
            predLabel.textContent = 'Status: High Risk 🚨';
            predMessage.textContent = 'This customer is likely to churn. Consider immediate intervention.';
        } else {
            probDisplay.className = 'probability prob-low';
            predLabel.textContent = 'Status: Retained ✅';
            predMessage.textContent = 'This customer is stable. Continue standard engagement.';
        }
    }

    // 5. Bulk Prediction Form Submit
    const bulkForm = document.getElementById('bulkForm');
    let bulkResultData = null;

    bulkForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const fileInput = document.getElementById('csvFile');
        const btnUpload = document.getElementById('btnUpload');
        
        if (fileInput.files.length === 0) return;
        
        btnUpload.textContent = 'Processing...';
        btnUpload.disabled = true;
        
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        
        try {
            const response = await fetch('/predict_bulk', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                bulkResultData = data;
                renderTable(data);
                document.getElementById('bulkResults').style.display = 'block';
            } else {
                alert('Error processing file: ' + data.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to process CSV file.');
        }
        
        btnUpload.textContent = 'Process CSV';
        btnUpload.disabled = false;
    });

    function renderTable(data) {
        if (!data || data.length === 0) return;
        
        const head = document.getElementById('tableHead');
        const body = document.getElementById('tableBody');
        
        head.innerHTML = '';
        body.innerHTML = '';
        
        const allKeys = Object.keys(data[0]);
        let headers = ['Churn_Prediction', 'Churn_Probability'];
        
        // Add all remaining columns from the dataset
        allKeys.forEach(key => {
            if (key !== 'Churn_Prediction' && key !== 'Churn_Probability') {
                headers.push(key);
            }
        });
        
        headers.forEach(key => {
            const th = document.createElement('th');
            th.textContent = key.replace('_', ' ');
            head.appendChild(th);
        });
        
        const displayData = data.slice(0, 100);
        
        displayData.forEach(row => {
            const tr = document.createElement('tr');
            
            headers.forEach(key => {
                const td = document.createElement('td');
                let val = row[key];
                
                if (key === 'Churn_Prediction') {
                    if (val === 'Yes') td.style.color = 'var(--color-risk)';
                    else td.style.color = 'var(--color-safe)';
                    td.style.fontWeight = 'bold';
                }
                if (key === 'Churn_Probability') {
                    val = (val * 100).toFixed(1) + '%';
                }
                
                td.textContent = val;
                tr.appendChild(td);
            });
            
            body.appendChild(tr);
        });
    }

    // 6. Export to CSV
    const btnExport = document.getElementById('btnExport');
    btnExport.addEventListener('click', () => {
        if (!bulkResultData) return;
        
        const headers = Object.keys(bulkResultData[0]);
        const csvContent = [
            headers.join(','),
            ...bulkResultData.map(row => headers.map(header => `"${row[header]}"`).join(','))
        ].join('\n');
        
        const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
        const link = document.createElement('a');
        const url = URL.createObjectURL(blob);
        
        link.setAttribute('href', url);
        link.setAttribute('download', 'churn_predictions_bulk.csv');
        link.style.visibility = 'hidden';
        
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });
});
