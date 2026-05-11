// DOM Elements
const tabBtns = document.querySelectorAll(".tab-btn");
const tabContents = document.querySelectorAll(".tab-content");

// Coloring Tab Elements
const dropZoneColoring = document.getElementById("dropZoneColoring");
const fileInputColoring = document.getElementById("fileInputColoring");
const dropZoneReferenceColoring = document.getElementById("dropZoneReferenceColoring");
const referenceInputColoring = document.getElementById("referenceInputColoring");
const processBtnColoring = document.getElementById("processBtnColoring");
const downloadZipBtnColoring = document.getElementById("downloadZipBtnColoring");
const originalImageColoring = document.getElementById("originalImageColoring");
const referenceImageColoring = document.getElementById("referenceImageColoring");
const processedImageColoring = document.getElementById("processedImageColoring");
const statusTextColoring = document.getElementById("statusTextColoring");
const paletteSectionColoring = document.getElementById("paletteSectionColoring");
const paletteSummaryColoring = document.getElementById("paletteSummaryColoring");
const indexedLabelsImageColoring = document.getElementById("indexedLabelsImageColoring");
const numberedLineArtImageColoring = document.getElementById("numberedLineArtImageColoring");
const paletteSwatchImageColoring = document.getElementById("paletteSwatchImageColoring");
const paletteGridColoring = document.getElementById("paletteGridColoring");
const localColorsInput = document.getElementById("localColorsInput");
const minKmeansAreaInput = document.getElementById("minKmeansAreaInput");
const mergeThresholdInput = document.getElementById("mergeThresholdInput");
const minClusterFractionInput = document.getElementById("minClusterFractionInput");
const sampleSizeInput = document.getElementById("sampleSizeInput");
const minSubfacetAreaInput = document.getElementById("minSubfacetAreaInput");
const minLabelAreaInput = document.getElementById("minLabelAreaInput");
const randomSeedInput = document.getElementById("randomSeedInput");
const stageColorRegionClustersInput = document.getElementById("stageColorRegionClustersInput");
const stageColorKmeansSampleSizeInput = document.getElementById("stageColorKmeansSampleSizeInput");
const stageColorKmeansRandomSeedInput = document.getElementById("stageColorKmeansRandomSeedInput");
const stageColorKmeansMaxIterInput = document.getElementById("stageColorKmeansMaxIterInput");
const stageColorKmeansEpsilonInput = document.getElementById("stageColorKmeansEpsilonInput");
const stageColorKmeansAttemptsInput = document.getElementById("stageColorKmeansAttemptsInput");
const stageColorMedianBlurKernelInput = document.getElementById("stageColorMedianBlurKernelInput");
const stageMinComponentAreaInput = document.getElementById("stageMinComponentAreaInput");
const stageColorComponentConnectivityInput = document.getElementById("stageColorComponentConnectivityInput");
const stageMinContourAreaInput = document.getElementById("stageMinContourAreaInput");
const stageContourApproximationEpsilonInput = document.getElementById("stageContourApproximationEpsilonInput");
const stageImageBorderPaddingInput = document.getElementById("stageImageBorderPaddingInput");
const stageAssignmentChunkSizeInput = document.getElementById("stageAssignmentChunkSizeInput");

// Line Tab Elements
const dropZoneLine = document.getElementById("dropZoneLine");
const fileInputLine = document.getElementById("fileInputLine");
const processBtnLine = document.getElementById("processBtnLine");
const downloadZipBtnLine = document.getElementById("downloadZipBtnLine");
const originalImageLine = document.getElementById("originalImageLine");
const processedImageLine = document.getElementById("processedImageLine");
const statusTextLine = document.getElementById("statusTextLine");

// Iterative Tab Elements
const dropZoneIterative = document.getElementById("dropZoneIterative");
const fileInputIterative = document.getElementById("fileInputIterative");
const startIterativeBtn = document.getElementById("startIterativeBtn");
const originalImageIterative = document.getElementById("originalImageIterative");
const statusTextIterative = document.getElementById("statusTextIterative");
const iterativeUploadSection = document.getElementById("iterativeUploadSection");
const iterativeExtractionSection = document.getElementById("iterativeExtractionSection");
const extractionPrompt = document.getElementById("extractionPrompt");
const extractBtn = document.getElementById("extractBtn");
const extractionStatus = document.getElementById("extractionStatus");
const currentResultImage = document.getElementById("currentResultImage");
const noResultText = document.getElementById("noResultText");
const currentResultContainer = document.getElementById("currentResultContainer");
const resultActions = document.getElementById("resultActions");
const acceptBtn = document.getElementById("acceptBtn");
const cancelIterativeBtn = document.getElementById("cancelIterativeBtn");
const endIterativeBtn = document.getElementById("endIterativeBtn");
const acceptedLayersList = document.getElementById("acceptedLayersList");
const acceptedCount = document.getElementById("acceptedCount");
const originalImageDisplay = document.getElementById("originalImageDisplay");
const remainingMaskDisplay = document.getElementById("remainingMaskDisplay");

// Modal elements
const cancelModal = document.getElementById("cancelModal");
const modalTitle = document.getElementById("modalTitle");
const modalMessage = document.getElementById("modalMessage");
const modalCancelBtn = document.getElementById("modalCancelBtn");
const modalOkBtn = document.getElementById("modalOkBtn");

// Configuration
const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50MB
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/bmp', 'image/webp'];

// State
let currentFileColoring = null;
let currentReferenceFileColoring = null;
let currentFileLine = null;
let currentFileIterative = null;
let activeTab = 'coloring';
let iterativeAcceptedLayers = [];
let colorPaletteResultReady = false;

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
 * Shows a custom confirmation modal
 * @param {string} message - Message to display in the modal
 * @returns {Promise<boolean>} Promise that resolves to true if OK clicked, false if Cancel clicked
 */
function showConfirmModal(message) {
  return new Promise((resolve) => {
    modalMessage.textContent = message;
    cancelModal.classList.remove("hidden");
    
    const handleOk = () => {
      cancelModal.classList.add("hidden");
      cleanup();
      resolve(true);
    };
    
    const handleCancel = () => {
      cancelModal.classList.add("hidden");
      cleanup();
      resolve(false);
    };
    
    const handleOverlayClick = (e) => {
      if (e.target === cancelModal) {
        handleCancel();
      }
    };
    
    const cleanup = () => {
      modalOkBtn.removeEventListener("click", handleOk);
      modalCancelBtn.removeEventListener("click", handleCancel);
      cancelModal.removeEventListener("click", handleOverlayClick);
    };
    
    modalOkBtn.addEventListener("click", handleOk);
    modalCancelBtn.addEventListener("click", handleCancel);
    cancelModal.addEventListener("click", handleOverlayClick);
  });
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
 * Reads palette extraction parameters from the coloring tab controls.
 * @returns {Object} Palette parameter values as strings for FormData
 */
function getColoringPaletteParams() {
  const minFacetArea = Math.max(
    Number(minSubfacetAreaInput.value || 0),
    Number(minLabelAreaInput.value || 0)
  );
  return {
    local_colors: localColorsInput.value,
    min_kmeans_area: minKmeansAreaInput.value,
    merge_threshold: mergeThresholdInput.value,
    min_cluster_fraction: minClusterFractionInput.value,
    sample_size: sampleSizeInput.value,
    min_subfacet_area: String(minFacetArea),
    min_label_area: String(minFacetArea),
    random_seed: randomSeedInput.value,
  };
}

/**
 * Reads region extraction parameters from the coloring tab controls.
 * @returns {Object} Region extraction parameter values as strings for FormData
 */
function getColoringExtractionParams() {
  return {
    stage_color_region_clusters: stageColorRegionClustersInput.value,
    stage_color_kmeans_sample_size: stageColorKmeansSampleSizeInput.value,
    stage_color_kmeans_random_seed: stageColorKmeansRandomSeedInput.value,
    stage_color_kmeans_max_iter: stageColorKmeansMaxIterInput.value,
    stage_color_kmeans_epsilon: stageColorKmeansEpsilonInput.value,
    stage_color_kmeans_attempts: stageColorKmeansAttemptsInput.value,
    stage_color_median_blur_kernel: stageColorMedianBlurKernelInput.value,
    stage_min_component_area: stageMinComponentAreaInput.value,
    stage_color_component_connectivity: stageColorComponentConnectivityInput.value,
    stage_min_contour_area: stageMinContourAreaInput.value,
    stage_contour_approximation_epsilon: stageContourApproximationEpsilonInput.value,
    stage_image_border_padding: stageImageBorderPaddingInput.value,
    stage_assignment_chunk_size: stageAssignmentChunkSizeInput.value,
  };
}

/**
 * Appends coloring stage parameters to the process request.
 * @param {FormData} formData - Request form data
 */
function appendColoringParams(formData) {
  const params = {
    ...getColoringExtractionParams(),
    ...getColoringPaletteParams(),
  };
  Object.entries(params).forEach(([key, value]) => {
    formData.append(key, value);
  });
}

/**
 * Handles coloring parameter edits by clearing stale generated output.
 */
function handleColoringParameterChange(event) {
  if (event?.target === minSubfacetAreaInput) {
    minLabelAreaInput.value = minSubfacetAreaInput.value;
  } else if (event?.target === minLabelAreaInput) {
    minSubfacetAreaInput.value = minLabelAreaInput.value;
  }

  resetColorPaletteUI();
  colorPaletteResultReady = false;
  downloadZipBtnColoring.disabled = true;
  if (currentFileColoring) {
    setStatus("Coloring parameters changed. Process again to update results.", false, false, 'coloring');
  }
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
  if (tab === 'coloring') {
    resetColorPaletteUI();
  }

  setStatus(`✓ Image ready (${formatFileSize(file.size)}). Click a button to process.`, false, true, tab);
  processBtn.disabled = false;
  downloadZipBtn.disabled = true;
  
  // Hide cost text when new image is selected for line tab
  if (tab === 'line') {
    const costTextElement = document.getElementById('costTextLine');
    if (costTextElement) {
      costTextElement.style.display = 'none';
    }
  }
}

/**
 * Validates and handles the optional reference image for coloring decomposition
 * @param {File} file - The reference file to handle
 */
function handleReferenceFile(file) {
  if (!ALLOWED_TYPES.includes(file.type)) {
    setStatus(`❌ Invalid reference file type. Allowed: ${ALLOWED_TYPES.map(t => t.split('/')[1]).join(', ')}`, true, false, 'coloring');
    referenceImageColoring.classList.add("hidden");
    currentReferenceFileColoring = null;
    return;
  }

  if (file.size > MAX_FILE_SIZE) {
    setStatus(`❌ Reference file too large (${formatFileSize(file.size)}). Max: ${formatFileSize(MAX_FILE_SIZE)}`, true, false, 'coloring');
    referenceImageColoring.classList.add("hidden");
    currentReferenceFileColoring = null;
    return;
  }

  currentReferenceFileColoring = file;

  const url = URL.createObjectURL(file);
  referenceImageColoring.src = url;
  referenceImageColoring.classList.remove("hidden");
  resetColorPaletteUI();

  if (currentFileColoring) {
    setStatus(`✓ Base image and reference image ready. Click a button to process.`, false, true, 'coloring');
  } else {
    setStatus(`✓ Reference image ready. Choose the base image to continue.`, false, true, 'coloring');
  }
}

/**
 * Clears palette results from the coloring tab.
 */
function resetColorPaletteUI() {
  if (!paletteSectionColoring) return;

  colorPaletteResultReady = false;
  paletteSectionColoring.classList.add("hidden");
  paletteSummaryColoring.textContent = "";
  paletteGridColoring.innerHTML = "";
  indexedLabelsImageColoring.removeAttribute("src");
  numberedLineArtImageColoring.removeAttribute("src");
  paletteSwatchImageColoring.removeAttribute("src");
  indexedLabelsImageColoring.classList.add("hidden");
  numberedLineArtImageColoring.classList.add("hidden");
  paletteSwatchImageColoring.classList.add("hidden");
}

/**
 * Fetches and renders palette metadata for the last coloring run.
 * @returns {Promise<boolean>} Whether palette rendering succeeded
 */
async function fetchColorPalette() {
  try {
    const res = await fetch("/get-color-palette", {
      method: "GET",
      credentials: "same-origin",
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const data = await res.json();
    renderColorPalette(data);
    return true;
  } catch (err) {
    console.error(err);
    resetColorPaletteUI();
    setStatus(`Palette unavailable: ${err.message}`, true, false, 'coloring');
    return false;
  }
}

/**
 * Renders the palette section in the coloring tab.
 * @param {Object} data - Palette API response
 */
function renderColorPalette(data) {
  if (!paletteSectionColoring) return;

  const summary = data.summary || {};
  const settings = data.settings || {};
  const palette = data.palette || [];
  paletteSummaryColoring.textContent = [
    `${summary.palette_size || palette.length} colors`,
    `${summary.facet_count || 0} facets`,
    `${summary.candidate_count || 0} local candidates`,
    `merge ${settings.merge_threshold ?? mergeThresholdInput.value}`,
    `local ${settings.local_colors ?? localColorsInput.value}`,
    `min facet ${settings.min_subfacet_area ?? minSubfacetAreaInput.value}px`,
  ].join(" · ");

  const cacheSuffix = `?t=${Date.now()}`;
  if (data.images && data.images.indexed_labels_preview) {
    indexedLabelsImageColoring.src = `${data.images.indexed_labels_preview}${cacheSuffix}`;
    indexedLabelsImageColoring.classList.remove("hidden");
  }
  if (data.images && data.images.numbered_line_art) {
    numberedLineArtImageColoring.src = `${data.images.numbered_line_art}${cacheSuffix}`;
    numberedLineArtImageColoring.classList.remove("hidden");
  }
  if (data.images && data.images.palette_swatch) {
    paletteSwatchImageColoring.src = `${data.images.palette_swatch}${cacheSuffix}`;
    paletteSwatchImageColoring.classList.remove("hidden");
  }

  paletteGridColoring.innerHTML = "";
  palette.forEach((color) => {
    const chip = document.createElement("div");
    chip.className = "palette-chip";

    const swatch = document.createElement("div");
    swatch.className = "palette-color";
    swatch.style.backgroundColor = color.hex;

    const text = document.createElement("div");
    const label = document.createElement("strong");
    label.textContent = `${color.index}. ${color.hex}`;
    const detail = document.createElement("span");
    detail.textContent = `${color.pixel_count || 0} px`;

    text.appendChild(label);
    text.appendChild(detail);
    chip.appendChild(swatch);
    chip.appendChild(text);
    paletteGridColoring.appendChild(chip);
  });

  paletteSectionColoring.classList.remove("hidden");
  colorPaletteResultReady = true;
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
  let processedSuccessfully = false;
  
  // Hide cost text for line decomposition when starting new request
  if (tab === 'line') {
    const costTextElement = document.getElementById('costTextLine');
    if (costTextElement) {
      costTextElement.style.display = 'none';
    }
  }

  const formData = new FormData();
  formData.append("image", currentFile);

  if (tab === 'coloring' && currentReferenceFileColoring) {
    formData.append("reference_image", currentReferenceFileColoring);
  }

  if (tab === 'coloring') {
    appendColoringParams(formData);
  }
  
  // Add MLLM model selection for line decomposition
  if (tab === 'line') {
    const mllmModelSelect = document.getElementById('mllmModelSelect');
    if (mllmModelSelect) {
      formData.append("mllm_model", mllmModelSelect.value);
    }
  }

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
    processedSuccessfully = true;
    if (tab === 'coloring') {
      const paletteReady = await fetchColorPalette();
      if (paletteReady) {
        setStatus("Preview and palette ready.", false, true, tab);
      }
    } else {
      setStatus("✓ Preview ready!", false, true, tab);
    }
    
    // Fetch and display cost for line decomposition
    if (tab === 'line') {
      try {
        const costRes = await fetch('/get-line-cost', {
          credentials: 'same-origin'
        });
        if (costRes.ok) {
          const costData = await costRes.json();
          const costTextElement = document.getElementById('costTextLine');
          if (costTextElement && costData.formatted) {
            costTextElement.textContent = `Cost: ${costData.formatted}`;
            costTextElement.style.display = 'inline';
          }
        } else {
          console.error('Failed to fetch cost:', costRes.status, costRes.statusText);
        }
      } catch (costErr) {
        console.error('Error fetching cost:', costErr);
      }
    }
  } catch (err) {
    console.error(err);
    setStatus(`❌ Error: ${err.message}`, true, false, tab);
  } finally {
    hideSpinner(processBtn);
    processBtn.disabled = false;
    downloadZipBtn.disabled = !processedSuccessfully || (tab === 'coloring' && !colorPaletteResultReady);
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

  dropZoneReferenceColoring.addEventListener("click", () => {
    referenceInputColoring.click();
  });

  dropZoneReferenceColoring.addEventListener("dragover", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneReferenceColoring.classList.add("dragover");
  });

  dropZoneReferenceColoring.addEventListener("dragleave", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneReferenceColoring.classList.remove("dragover");
  });

  dropZoneReferenceColoring.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneReferenceColoring.classList.remove("dragover");

    if (e.dataTransfer.files.length > 0) {
      handleReferenceFile(e.dataTransfer.files[0]);
    }
  });

  referenceInputColoring.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleReferenceFile(e.target.files[0]);
    }
  });

  // Store original button text
  processBtnColoring.dataset.originalText = "Preview Result";
  downloadZipBtnColoring.dataset.originalText = "Download ZIP";

  // Button click handlers
  processBtnColoring.addEventListener("click", () => processImage('coloring'));
  downloadZipBtnColoring.addEventListener("click", () => downloadZip('coloring'));

  [
    stageColorRegionClustersInput,
    stageColorKmeansSampleSizeInput,
    stageColorKmeansRandomSeedInput,
    stageColorKmeansMaxIterInput,
    stageColorKmeansEpsilonInput,
    stageColorKmeansAttemptsInput,
    stageColorMedianBlurKernelInput,
    stageMinComponentAreaInput,
    stageColorComponentConnectivityInput,
    stageMinContourAreaInput,
    stageContourApproximationEpsilonInput,
    stageImageBorderPaddingInput,
    stageAssignmentChunkSizeInput,
    localColorsInput,
    minKmeansAreaInput,
    mergeThresholdInput,
    minClusterFractionInput,
    sampleSizeInput,
    minSubfacetAreaInput,
    minLabelAreaInput,
    randomSeedInput,
  ].forEach((input) => {
    input.addEventListener("change", handleColoringParameterChange);
    input.addEventListener("input", handleColoringParameterChange);
  });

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
  
  // Hide cost text when MLLM model is changed
  const mllmModelSelect = document.getElementById('mllmModelSelect');
  if (mllmModelSelect) {
    mllmModelSelect.addEventListener('change', () => {
      const costTextElement = document.getElementById('costTextLine');
      if (costTextElement) {
        costTextElement.style.display = 'none';
      }
    });
  }

  // === Iterative Tab Event Listeners ===
  
  // Click on drop zone → open file dialog
  dropZoneIterative.addEventListener("click", () => {
    fileInputIterative.click();
  });

  // Drag over drop zone
  dropZoneIterative.addEventListener("dragover", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneIterative.classList.add("dragover");
  });

  dropZoneIterative.addEventListener("dragleave", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneIterative.classList.remove("dragover");
  });

  // Drop file
  dropZoneIterative.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZoneIterative.classList.remove("dragover");

    if (e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      handleIterativeFile(file);
    }
  });

  // File selected via dialog
  fileInputIterative.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleIterativeFile(e.target.files[0]);
    }
  });

  // Store original button text
  startIterativeBtn.dataset.originalText = "Start Extraction";
  extractBtn.dataset.originalText = "Extract";
  cancelIterativeBtn.dataset.originalText = "Cancel Process";
  endIterativeBtn.dataset.originalText = "End & Download All";

  // Button click handlers
  startIterativeBtn.addEventListener("click", startIterativeExtraction);
  extractBtn.addEventListener("click", extractIteration);
  acceptBtn.addEventListener("click", acceptIteration);
  cancelIterativeBtn.addEventListener("click", cancelIteration);
  endIterativeBtn.addEventListener("click", endIteration);

  // Enter key in prompt field
  extractionPrompt.addEventListener("keypress", (e) => {
    if (e.key === "Enter" && !extractBtn.disabled) {
      extractIteration();
    }
  });
}

/**
 * Handles file selection for iterative extraction
 * @param {File} file - The file to handle
 */
function handleIterativeFile(file) {
  // Validate file type
  if (!ALLOWED_TYPES.includes(file.type)) {
    statusTextIterative.textContent = `❌ Invalid file type. Allowed: ${ALLOWED_TYPES.map(t => t.split('/')[1]).join(', ')}`;
    statusTextIterative.classList.add("error");
    startIterativeBtn.disabled = true;
    originalImageIterative.classList.add("hidden");
    return;
  }

  // Validate file size
  if (file.size > MAX_FILE_SIZE) {
    statusTextIterative.textContent = `❌ File too large (${formatFileSize(file.size)}). Max: ${formatFileSize(MAX_FILE_SIZE)}`;
    statusTextIterative.classList.add("error");
    startIterativeBtn.disabled = true;
    originalImageIterative.classList.add("hidden");
    return;
  }

  currentFileIterative = file;
  const url = URL.createObjectURL(file);
  originalImageIterative.src = url;
  originalImageIterative.classList.remove("hidden");

  statusTextIterative.textContent = `✓ Image ready (${formatFileSize(file.size)}). Click Start to begin.`;
  statusTextIterative.classList.remove("error");
  statusTextIterative.classList.add("success");
  startIterativeBtn.disabled = false;
}

/**
 * Starts iterative extraction session
 */
async function startIterativeExtraction() {
  if (!currentFileIterative) return;

  startIterativeBtn.disabled = true;
  statusTextIterative.textContent = "⏳ Initializing session...";
  statusTextIterative.classList.remove("error", "success");
  showSpinner(startIterativeBtn);

  const formData = new FormData();
  formData.append("image", currentFileIterative);

  try {
    const res = await fetch("/start-iterative-extraction", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const data = await res.json();
    
    // Switch to extraction interface
    iterativeUploadSection.classList.add("hidden");
    iterativeExtractionSection.classList.remove("hidden");
    
    // Reset state
    iterativeAcceptedLayers = [];
    updateAcceptedLayersList();
    
    // Display original image and initial remaining mask
    originalImageDisplay.src = data.original_image_url;
    remainingMaskDisplay.src = data.remaining_mask_url;
    
    statusTextIterative.textContent = "✓ Session ready. Enter a prompt to start extracting.";
    statusTextIterative.classList.add("success");
    extractionStatus.textContent = "Enter a prompt and click Extract.";
    extractionStatus.classList.remove("error", "success");
    
  } catch (err) {
    console.error(err);
    statusTextIterative.textContent = `❌ Error: ${err.message}`;
    statusTextIterative.classList.add("error");
  } finally {
    hideSpinner(startIterativeBtn);
    startIterativeBtn.disabled = false;
  }
}

/**
 * Extracts line layer based on text prompt
 */
async function extractIteration() {
  const prompt = extractionPrompt.value.trim();
  
  if (!prompt) {
    extractionStatus.textContent = "⚠️ Please enter a prompt";
    extractionStatus.classList.add("error");
    return;
  }

  extractBtn.disabled = true;
  extractionPrompt.disabled = true;
  extractionStatus.textContent = "⏳ Extracting...";
  extractionStatus.classList.remove("error", "success");
  showSpinner(extractBtn);

  try {
    const res = await fetch("/extract-iteration", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ prompt }),
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    
    currentResultImage.src = url;
    currentResultImage.classList.remove("hidden");
    noResultText.style.display = "none";
    resultActions.classList.remove("hidden");
    
    extractionStatus.textContent = `✓ Extracted: "${prompt}". Accept it or try a different prompt.`;
    extractionStatus.classList.add("success");
    
  } catch (err) {
    console.error(err);
    extractionStatus.textContent = `❌ Error: ${err.message}`;
    extractionStatus.classList.add("error");
  } finally {
    hideSpinner(extractBtn);
    extractBtn.disabled = false;
    extractionPrompt.disabled = false;
  }
}

/**
 * Accepts current extraction result
 */
async function acceptIteration() {
  acceptBtn.disabled = true;
  extractBtn.disabled = true;
  extractionStatus.textContent = "⏳ Saving layer...";
  extractionStatus.classList.remove("error", "success");

  try {
    const res = await fetch("/accept-iteration", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({}),
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const data = await res.json();
    
    // Add to accepted layers list
    iterativeAcceptedLayers.push({
      prompt: data.prompt,
      imageUrl: currentResultImage.src
    });
    updateAcceptedLayersList();
    
    // Update remaining mask display
    if (data.remaining_mask_url) {
      remainingMaskDisplay.src = data.remaining_mask_url + '?t=' + Date.now(); // Add timestamp to avoid cache
    }
    
    // Clear current result
    currentResultImage.classList.add("hidden");
    noResultText.style.display = "block";
    resultActions.classList.add("hidden");
    extractionPrompt.value = "";
    
    extractionStatus.textContent = `✓ Layer "${data.prompt}" saved! Enter another prompt or click End.`;
    extractionStatus.classList.add("success");
    
  } catch (err) {
    console.error(err);
    extractionStatus.textContent = `❌ Error: ${err.message}`;
    extractionStatus.classList.add("error");
  } finally {
    acceptBtn.disabled = false;
    extractBtn.disabled = false;
  }
}

/**
 * Ends iterative extraction and downloads results
 */
async function endIteration() {
  if (iterativeAcceptedLayers.length === 0) {
    const confirmed = await showConfirmModal("No layers accepted yet. Do you want to end without saving anything?");
    if (!confirmed) {
      return;
    }
  }

  endIterativeBtn.disabled = true;
  extractBtn.disabled = true;
  extractionStatus.textContent = "⏳ Finalizing and creating ZIP...";
  extractionStatus.classList.remove("error", "success");
  showSpinner(endIterativeBtn);

  try {
    const res = await fetch("/end-iteration", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({}),
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const data = await res.json();
    
    // Download the ZIP
    extractionStatus.textContent = "⏳ Downloading ZIP...";
    
    const downloadRes = await fetch("/download-iterative-zip", {
      method: "GET",
    });

    if (!downloadRes.ok) {
      throw new Error("Download failed");
    }

    const blob = await downloadRes.blob();
    
    // Determine filename
    let fileName = "iterative_result.zip";
    const dispo = downloadRes.headers.get("Content-Disposition");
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

    extractionStatus.textContent = `✓ Complete! ${data.total_layers} layers saved and downloaded.`;
    extractionStatus.classList.add("success");
    
    // Reset to upload section after a delay
    setTimeout(() => {
      iterativeExtractionSection.classList.add("hidden");
      iterativeUploadSection.classList.remove("hidden");
      // Keep currentFileIterative so user can restart without re-uploading
      iterativeAcceptedLayers = [];
      // Keep the image visible and button enabled for easy restart
      startIterativeBtn.disabled = currentFileIterative ? false : true;
      statusTextIterative.textContent = currentFileIterative 
        ? "✓ Process complete. Click Start to extract again with the same image."
        : "Choose an image to get started.";
      statusTextIterative.classList.remove("error");
      statusTextIterative.classList.add("success");
    }, 3000);
    
  } catch (err) {
    console.error(err);
    extractionStatus.textContent = `❌ Error: ${err.message}`;
    extractionStatus.classList.add("error");
  } finally {
    hideSpinner(endIterativeBtn);
    endIterativeBtn.disabled = false;
    extractBtn.disabled = false;
  }
}

/**
 * Cancels the iterative extraction session without saving
 */
async function cancelIteration() {
  const confirmMessage = iterativeAcceptedLayers.length > 0
    ? `You have ${iterativeAcceptedLayers.length} accepted layer(s). Are you sure you want to cancel without downloading?`
    : "Are you sure you want to cancel the current session?";
  
  // Show custom modal instead of browser confirm
  const confirmed = await showConfirmModal(confirmMessage);
  if (!confirmed) {
    return;
  }

  cancelIterativeBtn.disabled = true;
  extractBtn.disabled = true;
  extractionStatus.textContent = "⏳ Cancelling session...";
  extractionStatus.classList.remove("error", "success");
  showSpinner(cancelIterativeBtn);

  try {
    const res = await fetch("/cancel-iteration", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({}),
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || `Server error: ${res.status}`);
    }

    const data = await res.json();
    
    // Reset to upload section
    iterativeExtractionSection.classList.add("hidden");
    iterativeUploadSection.classList.remove("hidden");
    // Keep currentFileIterative so user can restart without re-uploading
    iterativeAcceptedLayers = [];
    // Keep the image visible and button enabled for easy restart
    startIterativeBtn.disabled = currentFileIterative ? false : true;
    statusTextIterative.textContent = currentFileIterative
      ? "Session cancelled. Image is ready - click Start to try again."
      : "Session cancelled. Choose an image to start again.";
    statusTextIterative.classList.remove("error", "success");
    
  } catch (err) {
    console.error(err);
    extractionStatus.textContent = `❌ Error: ${err.message}`;
    extractionStatus.classList.add("error");
  } finally {
    hideSpinner(cancelIterativeBtn);
    cancelIterativeBtn.disabled = false;
    extractBtn.disabled = false;
  }
}

/**
 * Updates the accepted layers list display
 */
function updateAcceptedLayersList() {
  acceptedCount.textContent = iterativeAcceptedLayers.length;
  
  if (iterativeAcceptedLayers.length === 0) {
    acceptedLayersList.innerHTML = '<p class="info">No layers accepted yet.</p>';
    return;
  }
  
  acceptedLayersList.innerHTML = iterativeAcceptedLayers.map((layer, idx) => `
    <div class="accepted-layer-item">
      <img src="${layer.imageUrl}" alt="${layer.prompt}" />
      <span>${idx + 1}. ${layer.prompt}</span>
    </div>
  `).join('');
}

// Initialize when DOM is ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initializeEventListeners);
} else {
  initializeEventListeners();
}
