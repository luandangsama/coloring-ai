// DOM Elements
const tabBtns = document.querySelectorAll(".tab-btn");
const tabContents = document.querySelectorAll(".tab-content");

// Coloring Tab Elements
const dropZoneColoring = document.getElementById("dropZoneColoring");
const fileInputColoring = document.getElementById("fileInputColoring");
const processBtnColoring = document.getElementById("processBtnColoring");
const downloadZipBtnColoring = document.getElementById("downloadZipBtnColoring");
const originalImageColoring = document.getElementById("originalImageColoring");
const processedImageColoring = document.getElementById("processedImageColoring");
const statusTextColoring = document.getElementById("statusTextColoring");

// Line Tab Elements
const dropZoneLine = document.getElementById("dropZoneLine");
const fileInputLine = document.getElementById("fileInputLine");
const processBtnLine = document.getElementById("processBtnLine");
const downloadZipBtnLine = document.getElementById("downloadZipBtnLine");
const originalImageLine = document.getElementById("originalImageLine");
const processedImageLine = document.getElementById("processedImageLine");
const statusTextLine = document.getElementById("statusTextLine");

// Configuration
const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50MB
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/bmp', 'image/webp'];

// State
let currentFileColoring = null;
let currentFileLine = null;
let activeTab = 'coloring';

/**
 * Switch between tabs
 * @param {string} tabName - Name of the tab to switch to
 */
function switchTab(tabName) {
  activeTab = tabName;
  
  // Update tab buttons
  tabBtns.forEach(btn => {
    if (btn.dataset.tab === tabName) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });
  
  // Update tab content
  tabContents.forEach(content => {
    if (content.id === `${tabName}-tab`) {
      content.classList.add('active');
    } else {
      content.classList.remove('active');
    }
  });
}

/**
 * Sets the status message with optional styling
 * @param {string} message - Status message to display
 * @param {boolean} isError - Whether this is an error message
 * @param {boolean} isSuccess - Whether this is a success message
 * @param {string} tab - Which tab to update ('coloring' or 'line')
 */
function setStatus(message, isError = false, isSuccess = false, tab = 'coloring') {
  const statusText = tab === 'coloring' ? statusTextColoring : statusTextLine;
  statusText.textContent = message;
  statusText.classList.toggle("error", isError);
  statusText.classList.toggle("success", isSuccess);
}

/**
 * Formats byte size into human-readable format
 * @param {number} bytes - Size in bytes
 * @returns {string} Formatted size string
 */
function formatFileSize(bytes) {
  if (bytes === 0) return "0 Bytes";
  const k = 1024;
  const sizes = ["Bytes", "KB", "MB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return Math.round((bytes / Math.pow(k, i)) * 100) / 100 + " " + sizes[i];
}

/**
 * Shows loading spinner on button
 * @param {HTMLButtonElement} btn - Button element
 */
function showSpinner(btn) {
  btn.innerHTML = `<span class="spinner"></span> ${btn.dataset.originalText || btn.textContent}`;
}

/**
 * Hides loading spinner on button
 * @param {HTMLButtonElement} btn - Button element
 */
function hideSpinner(btn) {
  btn.innerHTML = btn.dataset.originalText || btn.textContent;
}

/**
 * Validates and handles the selected file
 * @param {File} file - The file to handle
 * @param {string} tab - Which tab this is for ('coloring' or 'line')
 */
function handleFile(file, tab = 'coloring') {
  const originalImage = tab === 'coloring' ? originalImageColoring : originalImageLine;
  const processedImage = tab === 'coloring' ? processedImageColoring : processedImageLine;
  const processBtn = tab === 'coloring' ? processBtnColoring : processBtnLine;
  const downloadZipBtn = tab === 'coloring' ? downloadZipBtnColoring : downloadZipBtnLine;
  
  // Validate file type
  if (!ALLOWED_TYPES.includes(file.type)) {
    setStatus(`❌ Invalid file type. Allowed: ${ALLOWED_TYPES.map(t => t.split('/')[1]).join(', ')}`, true, false, tab);
    processBtn.disabled = true;
    downloadZipBtn.disabled = true;
    originalImage.classList.add("hidden");
    processedImage.classList.add("hidden");
    return;
  }

  // Validate file size
  if (file.size > MAX_FILE_SIZE) {
    setStatus(`❌ File too large (${formatFileSize(file.size)}). Max: ${formatFileSize(MAX_FILE_SIZE)}`, true, false, tab);
    processBtn.disabled = true;
    downloadZipBtn.disabled = true;
    originalImage.classList.add("hidden");
    processedImage.classList.add("hidden");
    return;
  }

  if (tab === 'coloring') {
    currentFileColoring = file;
  } else {
    currentFileLine = file;
  }

  const url = URL.createObjectURL(file);
  originalImage.src = url;
  originalImage.classList.remove("hidden");
  processedImage.classList.add("hidden");

  setStatus(`✓ Image ready (${formatFileSize(file.size)}). Click a button to process.`, false, true, tab);
  processBtn.disabled = false;
  downloadZipBtn.disabled = false;
}

/**
 * Processes the image and shows preview
 * @param {string} tab - Which tab to process ('coloring' or 'line')
 */
async function processImage(tab = 'coloring') {
  const currentFile = tab === 'coloring' ? currentFileColoring : currentFileLine;
  const processedImage = tab === 'coloring' ? processedImageColoring : processedImageLine;
  const processBtn = tab === 'coloring' ? processBtnColoring : processBtnLine;
  const downloadZipBtn = tab === 'coloring' ? downloadZipBtnColoring : downloadZipBtnLine;
  const endpoint = tab === 'coloring' ? '/process' : '/process-line';
  
  if (!currentFile) return;

  processBtn.disabled = true;
  downloadZipBtn.disabled = true;
  setStatus("⏳ Processing preview...", false, false, tab);
  showSpinner(processBtn);

  const formData = new FormData();
  formData.append("image", currentFile);

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    processedImage.src = url;
    processedImage.classList.remove("hidden");
    setStatus("✓ Preview ready!", false, true, tab);
  } catch (err) {
    console.error(err);
    setStatus(`❌ Error: ${err.message}`, true, false, tab);
  } finally {
    hideSpinner(processBtn);
    processBtn.disabled = false;
    downloadZipBtn.disabled = false;
  }
}

/**
 * Downloads the pre-generated ZIP file
 * @param {string} tab - Which tab to download from ('coloring' or 'line')
 */
async function downloadZip(tab = 'coloring') {
  const downloadZipBtn = tab === 'coloring' ? downloadZipBtnColoring : downloadZipBtnLine;
  const endpoint = tab === 'coloring' ? '/download-zip' : '/download-line-zip';
  const defaultFilename = tab === 'coloring' ? 'coloring_result.zip' : 'line_result.zip';
  
  downloadZipBtn.disabled = true;
  setStatus("⏳ Downloading ZIP...", false, false, tab);
  showSpinner(downloadZipBtn);

  try {
    const res = await fetch(endpoint, {
      method: "GET",
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const blob = await res.blob();

    // Determine filename
    let fileName = defaultFilename;
    const dispo = res.headers.get("Content-Disposition");
    if (dispo && dispo.includes("filename=")) {
      const match = dispo.match(/filename="?([^"]+)"?/);
      if (match && match[1]) {
        fileName = match[1];
      }
    }

    // Trigger download
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);

    setStatus(`✓ ZIP downloaded (${formatFileSize(blob.size)})`, false, true, tab);
  } catch (err) {
    console.error(err);
    setStatus(`❌ Error: ${err.message}`, true, false, tab);
  } finally {
    hideSpinner(downloadZipBtn);
    downloadZipBtn.disabled = false;
  }
}

/**
 * Initializes event listeners
 */
function initializeEventListeners() {
  // Tab switching
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      switchTab(btn.dataset.tab);
    });
  });

  // === Coloring Tab Event Listeners ===
  
  // Click on drop zone → open file dialog
  dropZoneColoring.addEventListener("click", () => {
    fileInputColoring.click();
  });

  // Drag over drop zone
  dropZoneColoring.addEventListener("dragover", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneColoring.classList.add("dragover");
  });

  dropZoneColoring.addEventListener("dragleave", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneColoring.classList.remove("dragover");
  });

  // Drop file
  dropZoneColoring.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneColoring.classList.remove("dragover");

    if (e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      handleFile(file, 'coloring');
    }
  });

  // File selected via dialog
  fileInputColoring.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleFile(e.target.files[0], 'coloring');
    }
  });

  // Store original button text
  processBtnColoring.dataset.originalText = "Preview Result";
  downloadZipBtnColoring.dataset.originalText = "Download ZIP";

  // Button click handlers
  processBtnColoring.addEventListener("click", () => processImage('coloring'));
  downloadZipBtnColoring.addEventListener("click", () => downloadZip('coloring'));

  // === Line Tab Event Listeners ===
  
  // Click on drop zone → open file dialog
  dropZoneLine.addEventListener("click", () => {
    fileInputLine.click();
  });

  // Drag over drop zone
  dropZoneLine.addEventListener("dragover", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneLine.classList.add("dragover");
  });

  dropZoneLine.addEventListener("dragleave", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneLine.classList.remove("dragover");
  });

  // Drop file
  dropZoneLine.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneLine.classList.remove("dragover");

    if (e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      handleFile(file, 'line');
    }
  });

  // File selected via dialog
  fileInputLine.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleFile(e.target.files[0], 'line');
    }
  });

  // Store original button text
  processBtnLine.dataset.originalText = "Preview Result";
  downloadZipBtnLine.dataset.originalText = "Download ZIP";

  // Button click handlers
  processBtnLine.addEventListener("click", () => processImage('line'));
  downloadZipBtnLine.addEventListener("click", () => downloadZip('line'));
}

// Initialize when DOM is ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initializeEventListeners);
} else {
  initializeEventListeners();
}
