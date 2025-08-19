// متغیرهای سراسری
let currentTestType = '';
let testSession = null;
let loadingModal;

// راه‌اندازی اولیه
document.addEventListener('DOMContentLoaded', function() {
    loadingModal = new bootstrap.Modal(document.getElementById('loadingModal'));
    loadTheme();
    setupEventListeners();
});

// تنظیم Event Listeners
function setupEventListeners() {
    // Enter key برای چت
    document.getElementById('chatInput').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            sendChatMessage();
        }
    });
    
    // پیش‌نمایش تصویر
    document.getElementById('artworkFile').addEventListener('change', function(e) {
        previewImage(e.target.files[0]);
    });
}

// شروع تست
async function startTest() {
    const testType = document.getElementById('testType').value;
    if (!testType) {
        showAlert('لطفاً نوع تست را انتخاب کنید', 'warning');
        return;
    }
    
    try {
        showLoading();
        const response = await fetch('/start_test', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ test_type: testType })
        });
        
        const data = await response.json();
        hideLoading();
        
        if (data.success) {
            currentTestType = testType;
            testSession = data.session_id || 'active';
            showTestInstructions(data);
            showAlert('تست با موفقیت شروع شد', 'success');
        } else {
            showAlert(data.error || 'خطا در شروع تست', 'danger');
        }
    } catch (error) {
        hideLoading();
        showAlert('خطا در ارتباط با سرور', 'danger');
    }
}

// نمایش دستورالعمل‌های تست
function showTestInstructions(data) {
    const container = document.getElementById('testInstructions');
    const content = document.getElementById('instructionContent');
    const specificContent = document.getElementById('testSpecificContent');
    
    const instructions = {
        'stroke_precision': {
            title: 'تست دقت خط‌کشی',
            instruction: 'لطفاً خطوط موجود در تصویر هدف را با دقت تکرار کنید.',
            specific: data.target_path ? `<img src="${data.target_path}" class="img-fluid mb-3" alt="تصویر هدف">` : ''
        },
        'color_harmony': {
            title: 'تست هماهنگی رنگ',
            instruction: 'با استفاده از پالت رنگی ارائه شده، ترکیب هماهنگی از رنگ‌ها ایجاد کنید.',
            specific: data.color_palette ? createColorPalette(data.color_palette) : ''
        },
        'memory_sketch': {
            title: 'تست طراحی از حافظه',
            instruction: 'عناصر نمایش داده شده را به خاطر بسپارید و سپس از حافظه طراحی کنید.',
            specific: data.memory_elements ? createMemoryElements(data.memory_elements) : ''
        },
        'composition': {
            title: 'تست ترکیب‌بندی',
            instruction: 'عناصر داده شده را در یک ترکیب‌بندی متعادل و زیبا قرار دهید.',
            specific: ''
        },
        'speed_creativity': {
            title: 'تست خلاقیت سریع',
            instruction: 'در مدت زمان محدود، اثری خلاقانه و منحصربه‌فرد خلق کنید.',
            specific: '<div class="alert alert-info">زمان: ۵ دقیقه</div>'
        }
    };
    
    const testInfo = instructions[currentTestType] || instructions['composition'];
    
    content.innerHTML = `
        <h6>${testInfo.title}</h6>
        <p>${testInfo.instruction}</p>
    `;
    
    specificContent.innerHTML = testInfo.specific;
    container.style.display = 'block';
}

// ایجاد پالت رنگی
function createColorPalette(colors) {
    let paletteHTML = '<div class="color-palette mb-3"><h6>پالت رنگی:</h6><div class="d-flex flex-wrap">';
    colors.forEach(color => {
        paletteHTML += `<div class="color-sample" style="background-color: ${color}; width: 40px; height: 40px; margin: 5px; border: 1px solid #ccc; border-radius: 5px;" title="${color}"></div>`;
    });
    paletteHTML += '</div></div>';
    return paletteHTML;
}

// ایجاد عناصر حافظه
function createMemoryElements(elements) {
    let elementsHTML = '<div class="memory-elements mb-3"><h6>عناصر برای به‌خاطرسپاری:</h6><div class="row">';
    elements.forEach((element, index) => {
        elementsHTML += `<div class="col-md-4 mb-2"><div class="alert alert-secondary">${element}</div></div>`;
    });
    elementsHTML += '</div></div>';
    return elementsHTML;
}

// ارسال تست
async function submitTest() {
    const fileInput = document.getElementById('artworkFile');
    if (!fileInput.files[0]) {
        showAlert('لطفاً فایل اثر هنری خود را انتخاب کنید', 'warning');
        return;
    }
    
    if (!currentTestType) {
        showAlert('لطفاً ابتدا تست را شروع کنید', 'warning');
        return;
    }
    
    try {
        showLoading();
        const formData = new FormData();
        formData.append('image', fileInput.files[0]);
        formData.append('test_type', currentTestType);
        
        const response = await fetch('/submit_test', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        hideLoading();
        
        if (data.success) {
            showAlert('تست با موفقیت ارسال شد', 'success');
            // خودکار نتایج را نمایش بده
            setTimeout(() => getResults(), 1000);
        } else {
            showAlert(data.error || 'خطا در ارسال تست', 'danger');
        }
    } catch (error) {
        hideLoading();
        showAlert('خطا در ارسال فایل', 'danger');
    }
}

// دریافت نتایج
async function getResults() {
    try {
        showLoading();
        const response = await fetch('/get_results');
        const data = await response.json();
        hideLoading();
        
        if (data.success) {
            displayResults(data.results);
        } else {
            showAlert(data.error || 'نتایجی یافت نشد', 'warning');
        }
    } catch (error) {
        hideLoading();
        showAlert('خطا در دریافت نتایج', 'danger');
    }
}

// نمایش نتایج
function displayResults(results) {
    const container = document.getElementById('resultsContainer');
    const radarChart = document.getElementById('radarChart');
    const detailedResults = document.getElementById('detailedResults');
    
    // نمودار رادار
    if (results.radar_chart) {
        radarChart.innerHTML = `<img src="data:image/png;base64,${results.radar_chart}" class="img-fluid" alt="نمودار رادار">`;
    }
    
    // نتایج تفصیلی
    let detailedHTML = '<h6>نتایج تفصیلی:</h6>';
    
    if (results.overall_score !== undefined) {
        detailedHTML += `<div class="alert alert-info">
            <strong>امتیاز کلی: ${results.overall_score}/100</strong>
        </div>`;
    }
    
    if (results.scores) {
        detailedHTML += '<div class="row">';
        Object.keys(results.scores).forEach(key => {
            const score = results.scores[key];
            const label = getScoreLabel(key);
            detailedHTML += `
                <div class="col-md-6 mb-2">
                    <div class="progress-container">
                        <label>${label}</label>
                        <div class="progress">
                            <div class="progress-bar bg-${getProgressColor(score)}" role="progressbar" style="width: ${score}%" aria-valuenow="${score}" aria-valuemin="0" aria-valuemax="100">
                                ${score}%
                            </div>
                        </div>
                    </div>
                </div>
            `;
        });
        detailedHTML += '</div>';
    }
    
    if (results.feedback) {
        detailedHTML += `<div class="alert alert-light">
            <h6>بازخورد:</h6>
            <p>${results.feedback}</p>
        </div>`;
    }
    
    detailedResults.innerHTML = detailedHTML;
    container.style.display = 'block';
}

// برچسب‌های فارسی برای امتیازها
function getScoreLabel(key) {
    const labels = {
        'stroke_precision': 'دقت خط‌کشی',
        'color_harmony': 'هماهنگی رنگ',
        'memory_sketch': 'طراحی از حافظه',
        'composition': 'ترکیب‌بندی',
        'speed_creativity': 'خلاقیت سریع',
        'technical_skill': 'مهارت فنی',
        'creativity': 'خلاقیت',
        'color_usage': 'استفاده از رنگ',
        'line_quality': 'کیفیت خط',
        'overall_composition': 'ترکیب‌بندی کلی'
    };
    return labels[key] || key;
}

// رنگ نوار پیشرفت
function getProgressColor(score) {
    if (score >= 80) return 'success';
    if (score >= 60) return 'info';
    if (score >= 40) return 'warning';
    return 'danger';
}

// بازنشانی تست‌ها
async function resetTests() {
    if (!confirm('آیا مطمئن هستید که می‌خواهید تمام تست‌ها را بازنشانی کنید؟')) {
        return;
    }
    
    try {
        showLoading();
        const response = await fetch('/reset_tests', {
            method: 'POST'
        });
        
        const data = await response.json();
        hideLoading();
        
        if (data.success) {
            // پاک کردن UI
            currentTestType = '';
            testSession = null;
            document.getElementById('testType').value = '';
            document.getElementById('artworkFile').value = '';
            document.getElementById('imagePreview').innerHTML = '';
            document.getElementById('testInstructions').style.display = 'none';
            document.getElementById('resultsContainer').style.display = 'none';
            
            showAlert('تست‌ها با موفقیت بازنشانی شدند', 'success');
        } else {
            showAlert(data.error || 'خطا در بازنشانی', 'danger');
        }
    } catch (error) {
        hideLoading();
        showAlert('خطا در ارتباط با سرور', 'danger');
    }
}

// ارسال پیام چت
async function sendChatMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();
    
    if (!message) return;
    
    // نمایش پیام کاربر
    addChatMessage(message, 'user');
    input.value = '';
    
    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ message: message })
        });
        
        const data = await response.json();
        
        if (data.success) {
            addChatMessage(data.response, 'bot');
        } else {
            addChatMessage('متأسفم، خطایی رخ داد. لطفاً دوباره تلاش کنید.', 'bot');
        }
    } catch (error) {
        addChatMessage('خطا در ارتباط با سرور', 'bot');
    }
}

// افزودن پیام به چت
function addChatMessage(message, sender) {
    const container = document.getElementById('chatContainer');
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${sender}-message`;
    
    const senderLabel = sender === 'user' ? 'شما' : 'PicassoChatBot';
    messageDiv.innerHTML = `<strong>${senderLabel}:</strong> ${message}`;
    
    container.appendChild(messageDiv);
    container.scrollTop = container.scrollHeight;
}

// پیش‌نمایش تصویر
function previewImage(file) {
    const preview = document.getElementById('imagePreview');
    
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            preview.innerHTML = `<img src="${e.target.result}" class="img-fluid" style="max-height: 200px;" alt="پیش‌نمایش">`;
        };
        reader.readAsDataURL(file);
    } else {
        preview.innerHTML = '';
    }
}

// تغییر تم
function toggleTheme() {
    const body = document.body;
    const themeIcon = document.getElementById('themeIcon');
    
    if (body.classList.contains('dark-theme')) {
        body.classList.remove('dark-theme');
        themeIcon.className = 'fas fa-moon';
        localStorage.setItem('theme', 'light');
    } else {
        body.classList.add('dark-theme');
        themeIcon.className = 'fas fa-sun';
        localStorage.setItem('theme', 'dark');
    }
}

// بارگذاری تم
function loadTheme() {
    const savedTheme = localStorage.getItem('theme');
    const themeIcon = document.getElementById('themeIcon');
    
    if (savedTheme === 'dark') {
        document.body.classList.add('dark-theme');
        themeIcon.className = 'fas fa-sun';
    } else {
        themeIcon.className = 'fas fa-moon';
    }
}

// نمایش لودینگ
function showLoading() {
    loadingModal.show();
}

// پنهان کردن لودینگ
function hideLoading() {
    loadingModal.hide();
}

// نمایش هشدار
function showAlert(message, type) {
    // حذف هشدارهای قبلی
    const existingAlerts = document.querySelectorAll('.floating-alert');
    existingAlerts.forEach(alert => alert.remove());
    
    // ایجاد هشدار جدید
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} floating-alert`;
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" onclick="this.parentElement.remove()"></button>
    `;
    
    document.body.appendChild(alertDiv);
    
    // حذف خودکار پس از ۵ ثانیه
    setTimeout(() => {
        if (alertDiv.parentNode) {
            alertDiv.remove();
        }
    }, 5000);
}
