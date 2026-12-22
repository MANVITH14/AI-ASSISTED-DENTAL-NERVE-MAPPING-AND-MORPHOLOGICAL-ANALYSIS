/**
 * AI-Assisted Dental Nerve Mapping
 * Clinical UI Interactions: Drag-and-drop, preview, modal inspection, and loading state.
 */

document.addEventListener("DOMContentLoaded", () => {
  // --------------------------------------------------------------------------
  // 1. Drag-and-Drop & File Preview in Upload Form
  // --------------------------------------------------------------------------
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("image-input");
  const previewContainer = document.getElementById("preview-container");
  const previewImg = document.getElementById("preview-thumbnail");
  const previewName = document.getElementById("preview-name");
  const previewSize = document.getElementById("preview-size");
  const uploadForm = document.getElementById("analysis-upload-form");
  const loadingState = document.getElementById("loading-state");
  const submitBtn = document.getElementById("submit-btn");

  function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return "0 Bytes";
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ["Bytes", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + " " + sizes[i];
  }

  function handleFileSelection(file) {
    if (!file) return;

    // Check extension
    const allowed = ["image/jpeg", "image/png", "image/jpg"];
    if (!allowed.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png)$/i)) {
      alert("Unsupported file format. Please choose a .jpg, .jpeg, or .png panoramic X-ray.");
      if (fileInput) fileInput.value = "";
      return;
    }

    // Check size limit (16 MB)
    const maxBytes = 16 * 1024 * 1024;
    if (file.size > maxBytes) {
      alert("File exceeds the maximum allowable size of 16 MB.");
      if (fileInput) fileInput.value = "";
      return;
    }

    if (previewContainer && previewImg && previewName && previewSize) {
      const reader = new FileReader();
      reader.onload = (e) => {
        previewImg.src = e.target.result;
        previewName.textContent = file.name;
        previewSize.textContent = formatBytes(file.size);
        previewContainer.style.display = "flex";
      };
      reader.readAsDataURL(file);
    }
  }

  if (dropzone && fileInput) {
    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const dt = e.dataTransfer;
      const files = dt.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        handleFileSelection(files[0]);
      }
    });

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
      }
    });
  }

  // --------------------------------------------------------------------------
  // 2. Loading State on Form Submission
  // --------------------------------------------------------------------------
  if (uploadForm && loadingState) {
    uploadForm.addEventListener("submit", () => {
      if (fileInput && fileInput.files && fileInput.files.length > 0) {
        loadingState.style.display = "block";
        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Analyzing Radiograph...";
        }
      }
    });
  }

  // --------------------------------------------------------------------------
  // 3. Clinical Image Modal Inspection
  // --------------------------------------------------------------------------
  const modal = document.getElementById("image-modal");
  const modalImg = document.getElementById("modal-img");
  const modalCaption = document.getElementById("modal-caption");
  const modalClose = document.getElementById("modal-close");

  function openModal(src, caption) {
    if (!modal || !modalImg) return;
    modalImg.src = src;
    if (modalCaption) modalCaption.textContent = caption || "Clinical Image Preview";
    modal.style.display = "flex";
    document.body.style.overflow = "hidden";
  }

  function closeModal() {
    if (!modal) return;
    modal.style.display = "none";
    document.body.style.overflow = "auto";
  }

  document.querySelectorAll("[data-zoomable]").forEach((img) => {
    img.addEventListener("click", () => {
      const caption = img.getAttribute("alt") || img.getAttribute("data-caption") || "Clinical Image";
      openModal(img.src, caption);
    });
  });

  if (modalClose) {
    modalClose.addEventListener("click", closeModal);
  }

  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) {
        closeModal();
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal && modal.style.display === "flex") {
      closeModal();
    }
  });
});
